import base64,json,subprocess,sys,time,urllib.request,shutil,io
from PIL import Image
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parent;out=ROOT/"demo-results";out.mkdir(exist_ok=True)
# Use freshly recorded results for the browser test; do not overwrite a published benchmark.
recorded=ROOT/"docs/resolution-benchmark.json";fresh=out/"resolution-benchmark.json"
if not recorded.exists():shutil.copyfile(fresh,recorded)
else:
    saved=json.loads(recorded.read_text());new=json.loads(fresh.read_text())
    assert saved["opencv"]==new["opencv"]
    assert len(saved["rows"])==len(new["rows"])==40
    for a,b in zip(saved["rows"],new["rows"]):
        assert {k:v for k,v in a.items() if k!="median_ms"}=={k:v for k,v in b.items() if k!="median_ms"}
    print("RECORDED_BENCHMARK_VERIFIED",flush=True)
server=subprocess.Popen([sys.executable,"studio_server.py","--port","8765"],cwd=ROOT)
try:
    for _ in range(80):
        try:urllib.request.urlopen("http://127.0.0.1:8765/",timeout=.5).close();break
        except OSError:time.sleep(.15)
    with sync_playwright() as p:
        browser=p.chromium.launch();page=browser.new_page(viewport={"width":1440,"height":1000})
        errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto("http://127.0.0.1:8765/")
        def shot(name):
            assert page.locator("html").evaluate("(el) => el.scrollWidth <= el.clientWidth")
            page.screenshot(path=str(out/(name+".jpg")),type="jpeg",quality=86,full_page=True)
        page.locator("#face").click();expect(page.locator("#imageName")).to_contain_text("Public face sample");expect(page.locator("#run")).to_be_enabled()
        page.locator("#run").click();expect(page.locator("#status")).to_contain_text("Detection complete")
        assert int(page.locator("#count").inner_text())>=1
        page.locator(".region").first.click();assert page.locator(".region").first.get_attribute("aria-pressed")=="true"
        expect(page.locator("#notice")).to_be_hidden()
        shot("inspection-desktop")
        page.locator("#overlay").click();assert page.locator("#overlay").get_attribute("aria-pressed")=="false";page.locator("#overlay").click()
        with page.expect_download() as dl:page.locator("#json").click()
        r=json.loads(Path(dl.value.path()).read_text());assert len(r["boxes"])>=1
        with page.expect_download() as dl:page.locator("#png").click()
        assert Path(dl.value.path()).read_bytes().startswith(b"\x89PNG")
        page.locator("#coins").click();expect(page.locator("#imageName")).to_contain_text("Coins");expect(page.locator("#run")).to_be_enabled()
        page.locator("#run").click();expect(page.locator("#status")).to_contain_text("Detection complete")
        shot("negative-control")
        page.locator("#neighbors").fill("12");expect(page.locator("#count")).to_have_text("—")
        page.locator("#run").click();expect(page.locator("#status")).to_contain_text("Detection complete")
        expect(page.locator("#count")).to_have_text("0")
        page.locator("#reset").click()
        test_image=io.BytesIO();Image.new("RGB",(64,48),(30,30,30)).save(test_image,format="PNG")
        page.locator("#upload").set_input_files({"name":"blank.png","mimeType":"image/png","buffer":test_image.getvalue()})
        expect(page.locator("#imageName")).to_have_text("blank.png");expect(page.locator("#run")).to_be_enabled()
        page.locator("#run").click();expect(page.locator("#status")).to_contain_text("Detection complete");expect(page.locator("#count")).to_have_text("0")
        page.locator('[data-tab="bench"]').click();page.wait_for_selector(".bench-chart")
        page.select_option("#benchNeighbors","8");shot("benchmark-desktop")
        page.set_viewport_size({"width":390,"height":844});page.locator('[data-tab="inspect"]').click()
        page.locator("#face").click();expect(page.locator("#imageName")).to_contain_text("Public face sample");expect(page.locator("#run")).to_be_enabled()
        page.locator("#run").click();expect(page.locator("#status")).to_contain_text("Detection complete")
        page.locator('[data-pane="results"]').click();expect(page.locator("#notice")).to_be_visible();shot("inspection-mobile")
        page.locator("#upload").set_input_files({"name":"bad.png","mimeType":"image/png","buffer":b"invalid"})
        expect(page.locator("#status")).to_contain_text("Invalid or oversized image")
        page.locator("#clear").click();expect(page.locator("#imageName")).to_have_text("No image")
        expect(page.locator("#run")).to_be_disabled()
        assert not errors,errors
        browser.close()
finally:server.terminate();server.wait(timeout=10)
for f in sorted(out.glob("*.jpg")):
    raw=base64.b64encode(f.read_bytes()).decode()
    for i in range(0,len(raw),6000):print(f"SHOT_{f.stem}_{i//6000} "+raw[i:i+6000],flush=True)
print("BROWSER_CHECKS_PASSED",flush=True)
