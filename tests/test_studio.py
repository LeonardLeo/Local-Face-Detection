import io
import numpy as np
import pytest
from PIL import Image
from studio_server import decode,configuration,inspect,MAX_PIXELS
from skimage import data
import cv2

def png(image):
    b=io.BytesIO();image.save(b,format="PNG");return b.getvalue()
def test_decode_and_configuration():
    x=decode(png(Image.new("RGB",(70,40),(255,0,0))))
    assert x.shape==(40,70,3) and list(x[0,0])==[0,0,255]
    for q in [{"scale_factor":["nan"]},{"max_side":["1601"]},{"min_neighbors":["0"]},{"x":["1"]},{"min_size":["20","30"]}]:
        with pytest.raises(ValueError):configuration(q)
    with pytest.raises(ValueError):decode(b"garbage")
def test_pixel_limit():
    with pytest.raises(ValueError):decode(png(Image.new("L",(4001,4000))))
def test_inspection_bounds():
    x=cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2BGR)
    r=inspect(x,configuration({"max_side":["256"]}))
    assert (r["width"],r["height"],r["processed_width"])==(512,512,256)
    for b in r["boxes"]:
        assert 0<=b["x"]<512 and 0<=b["y"]<512 and b["x"]+b["width"]<=512 and b["y"]+b["height"]<=512
def test_blank():
    r=inspect(np.zeros((256,256,3),np.uint8),configuration({}))
    assert r["boxes"]==[]

def test_exif_orientation():
    im=Image.new("RGB",(80,40))
    exif=im.getexif();exif[274]=6
    b=io.BytesIO();im.save(b,format="JPEG",exif=exif)
    assert decode(b.getvalue()).shape==(80,40,3)

def test_local_origin_guard():
    from studio_server import Handler
    from types import SimpleNamespace
    h=object.__new__(Handler);h.server=SimpleNamespace(server_port=8765)
    h.headers={"Host":"127.0.0.1:8765","Origin":"http://127.0.0.1:8765","Sec-Fetch-Site":"same-origin"}
    assert h.allowed()
    h.headers["Origin"]="https://example.com"
    assert not h.allowed()
    h.headers={"Host":"example.com"}
    assert not h.allowed()
