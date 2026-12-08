"""Loopback-only still-image workbench. Inputs remain in process memory."""
import argparse,io,json,time,warnings
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
import cv2
import numpy as np
from PIL import Image,ImageOps
from skimage import data
from detect import FaceDetector,annotate

ROOT=Path(__file__).resolve().parent
MAX_BYTES=15*1024*1024
MAX_PIXELS=16_000_000
FORMATS={"JPEG","PNG","WEBP"}
def decode(raw):
    if not raw or len(raw)>MAX_BYTES:raise ValueError("Choose a JPEG, PNG or WebP under 15 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in FORMATS or getattr(im,"n_frames",1)!=1:raise ValueError("Only still JPEG, PNG and WebP images are supported.")
                if im.width*im.height>MAX_PIXELS:raise ValueError("Image exceeds 16 million pixels.")
                return cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")),cv2.COLOR_RGB2BGR)
    except (OSError,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
        raise ValueError("Invalid or oversized image.") from exc

def configuration(q):
    defaults={"scale_factor":1.1,"min_neighbors":5,"min_size":30,"max_side":1600}
    if set(q)-set(defaults) or any(len(v)!=1 for v in q.values()):raise ValueError("Invalid parameter names.")
    bounds={"scale_factor":(1.05,1.4),"min_neighbors":(1,15),"min_size":(20,300),"max_side":(128,1600)}
    for k,v in q.items():
        defaults[k]=float(v[0]) if k=="scale_factor" else int(v[0])
    if any(not a<=defaults[k]<=b for k,(a,b) in bounds.items()):raise ValueError("Detector setting outside supported range.")
    return defaults

def inspect(image,config):
    detector=FaceDetector(**config)
    start=time.perf_counter();boxes=detector.detect(image);ms=(time.perf_counter()-start)*1000
    h,w=image.shape[:2]
    scale=min(1,config["max_side"]/max(h,w))
    return {"width":w,"height":h,"processed_width":max(1,round(w*scale)),"processed_height":max(1,round(h*scale)),
        "detection_ms":round(ms,2),"configuration":config,"boxes":[dict(zip(("x","y","width","height"),b)) for b in boxes],
        "method":"OpenCV frontal-face Haar cascade","coordinate_system":"EXIF-oriented source pixels"}

def encode(image):
    ok,buf=cv2.imencode(".png",image)
    if not ok:raise RuntimeError("Image encoding failed")
    return buf.tobytes()

class Handler(BaseHTTPRequestHandler):
    server_version="LocalImageWorkbench/1.0"
    def log_message(self,*args):pass
    def response(self,body,status=200,mime="application/json"):
        self.send_response(status);self.send_header("Content-Type",mime);self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers();self.wfile.write(body)
    def json(self,obj,status=200):self.response(json.dumps(obj,allow_nan=False).encode(),status)
    def allowed(self):
        host=f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host")==host and self.headers.get("Origin") in (None,"http://"+host) and self.headers.get("Sec-Fetch-Site") in (None,"same-origin","none")
    def do_GET(self):
        if not self.allowed():return self.json({"error":"Local origin required"},403)
        path=urlsplit(self.path).path
        files={"/":("index.html","text/html; charset=utf-8"),"/style.css":("style.css","text/css"),"/app.js":("app.js","application/javascript")}
        if path in files:
            name,mime=files[path];return self.response((ROOT/"studio"/name).read_bytes(),mime=mime)
        if path=="/sample/face":return self.response(encode(cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2BGR)),mime="image/png")
        if path=="/sample/coins":return self.response(encode(data.coins()),mime="image/png")
        if path=="/benchmark":
            file=ROOT/"docs/resolution-benchmark.json"
            return self.response(file.read_bytes()) if file.exists() else self.json({"error":"Benchmark not recorded"},404)
        return self.json({"error":"Not found"},404)
    def do_POST(self):
        if not self.allowed():return self.json({"error":"Local origin required"},403)
        url=urlsplit(self.path)
        if url.path not in ("/detect","/normalise"):return self.json({"error":"Not found"},404)
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=MAX_BYTES:raise ValueError("Image must be under 15 MiB.")
            if self.headers.get("Content-Type")!="application/octet-stream":raise ValueError("Expected image bytes.")
            self.connection.settimeout(15)
            raw=self.rfile.read(n)
            if len(raw)!=n:raise ValueError("Incomplete image.")
            image=decode(raw)
            if url.path=="/normalise":return self.response(encode(image),mime="image/png")
            return self.json(inspect(image,configuration(parse_qs(url.query,keep_blank_values=True))))
        except (ValueError,TimeoutError,cv2.error) as exc:return self.json({"error":str(exc)},400)
        except Exception:return self.json({"error":"Local processing failed."},500)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--port",type=int,default=8765);a=p.parse_args()
    with HTTPServer(("127.0.0.1",a.port),Handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
if __name__=="__main__":main()
