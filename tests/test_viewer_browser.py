"""Opt-in real-browser regression: ROOF_BROWSER_TESTS=1 pytest tests/test_viewer_browser.py.

Uses an installed Chrome and websocket-client; no data downloads or browser installs.
"""
import base64
import json
import os
import shutil
import subprocess
import threading
import time
from urllib.request import urlopen

import numpy as np
from PIL import Image
import pytest
import torch

from roof_segmentation.viewer.server import make_server
from roof_segmentation.viewer.labeling import LabelingService
from roof_segmentation.viewer.service import Patch, ViewerService

pytestmark = pytest.mark.skipif(os.environ.get("ROOF_BROWSER_TESTS") != "1", reason="opt-in installed-browser check")


def test_browser_sampling_navigation_grid_and_transform_order(tmp_path):
    websocket = pytest.importorskip("websocket")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("Chrome/Chromium is not installed")
    torch.set_num_threads(1)
    valid = np.ones((32, 32), dtype=np.uint8)
    valid[:12] = 0
    Image.fromarray(valid).save(tmp_path / "valid.png")
    labels = np.zeros((32, 32), dtype=np.uint8)
    labels[8:24, 8:24] = 2
    Image.fromarray(labels).save(tmp_path / "mask.png")
    scenes = []
    for index in range(3):
        image = np.full((32, 32, 3), [40,150,40], dtype=np.uint8)
        image[8:24,8:24] = [200,30,30]
        Image.fromarray(image).save(tmp_path / f"{index}.png")
        geo = {"bounds": [2540000 + index * 100, 1150000, 2540064 + index * 100, 1150064], "crs": "EPSG:2056"}
        scenes.append({"id": f"scene-{index}", "split": "train", "images": {"modern": {"path": f"{index}.png", **geo}},
                       "masks": {"automatic": {"path": "mask.png", "validity": "valid.png", "reference": "modern", **geo}}})
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(scenes))

    class Maps:
        enabled = True
        def fetch(self, source, bounds, size):
            image = torch.linspace(0, 1, size[0] * size[1]).reshape(1, *size).expand(3, -1, -1)
            return Patch(image, torch.ones(1, *size, dtype=torch.bool), "Synthetic browser fixture")
        def stats(self):
            return {"requests": 0, "cache_hits": 0, "cache_bytes": 0}

    viewer = ViewerService(catalog, Maps())
    viewer.labeling = LabelingService(viewer,tmp_path / "manual")
    server, token = make_server(viewer, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    profile = tmp_path / "chrome-profile"
    process = None
    ws = None
    try:
        process = subprocess.Popen([chrome, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                                    f"--user-data-dir={profile}", "--remote-debugging-port=0",
                                    f"http://127.0.0.1:{server.server_port}/#token={token}"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 15
        while not (profile / "DevToolsActivePort").exists():
            if process.poll() is not None or time.monotonic() > deadline:
                raise AssertionError("Chrome failed to start")
            time.sleep(.05)
        port = (profile / "DevToolsActivePort").read_text().splitlines()[0]
        deadline = time.monotonic() + 10
        while True:
            with urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as response:
                pages = [target for target in json.load(response) if target["type"] == "page"]
            if pages:
                page = pages[0]
                break
            assert time.monotonic() < deadline, "Chrome did not open a page target"
            time.sleep(.05)
        ws = websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True, timeout=40)
        serial = 0

        def call(method, params):
            nonlocal serial
            serial += 1
            ws.send(json.dumps({"id": serial, "method": method, "params": params}))
            while True:
                result = json.loads(ws.recv())
                if result.get("id") == serial:
                    assert "error" not in result, result
                    return result["result"]

        def evaluate(code):
            result = call("Runtime.evaluate", {"expression": code, "returnByValue": True, "awaitPromise": True, "userGesture": True})
            assert "exceptionDetails" not in result, result
            return result["result"].get("value")

        deadline = time.monotonic() + 20
        while not evaluate('typeof state !== "undefined" && !!state.result && $("loading").hidden'):
            assert time.monotonic() < deadline, evaluate('JSON.stringify({url:location.href,body:document.body.innerText,ready:document.readyState,scripts:[...document.scripts].map(s=>s.src)})')
            time.sleep(.05)
        evaluate('''window.qaClick = async id => {
          const generation = state.generation;
          document.querySelector(`[data-location="${id}"]`).click();
          for(let i=0;i<300;i++) {
            await new Promise(r=>setTimeout(r,30));
            if(state.generation>generation && $("loading").hidden) {
              if(!$("error").hidden) throw Error($("error").textContent);
              return state.result.metadata.scene_id;
            }
          }
          throw Error("Preview did not finish");
        }; true''')
        first = evaluate('qaClick("random")')
        second = evaluate('qaClick("random")')
        assert first != second
        assert evaluate('''(async()=>{ $("seed").value=52; changed(); clearTimeout(state.timer); await preview(); return state.result.metadata.scene_id; })()''') == second
        evaluate('qaClick("invalid")')
        assert evaluate('$("source").value') == "catalog:modern"
        assert evaluate('!$("showClasses").disabled && !$("showInvalid").disabled')
        for location in ("cathedral", "palud", "saint_sulpice", "ecublens"):
            evaluate('qaClick("invalid")')
            evaluate(f'qaClick("{location}")')
            assert evaluate('$("source").value') == "2026"
            assert evaluate('$("showClasses").disabled && $("maskStatus").textContent.includes("No matching roof mask")')
        evaluate('$("source").value="1946"; $("source").dispatchEvent(new Event("change")); clearTimeout(state.timer); true')
        evaluate('qaClick("invalid")')
        evaluate('qaClick("cathedral")')
        assert evaluate('$("source").value') == "1946"
        evaluate('''["brightness","contrast","exposure","gain","gamma"].forEach(name=>{
          $("addType").value=name; $("addTransform").click();
        }); clearTimeout(state.timer); true''')
        before = evaluate('readRecipe().input_transforms.map(t=>t.name)')
        evaluate('document.querySelector("#transforms .transform-card:last-child .order-buttons button").click(); clearTimeout(state.timer); true')
        after = evaluate('readRecipe().input_transforms.map(t=>t.name)')
        assert after[-2:] == [before[-1], before[-2]]
        assert evaluate('JSON.parse($("recipeJson").value).input_transforms.map(t=>t.name)') == after
        assert evaluate('(async()=>{const exported=await api("/api/recipe",{recipe:readRecipe()}); return exported.recipe.input_transforms.map(t=>t.name)})()') == after
        evaluate('$("pixelated").click(); true')
        assert evaluate('Number($("zoom").value)') == 4
        assert evaluate('''[...document.querySelectorAll(".image-stage")].every(stage=>{
          const content=stage.querySelector(".image-content");
          return content.offsetWidth===content.querySelector("img").naturalWidth*4
            && stage.scrollWidth>stage.clientWidth
            && getComputedStyle(content.querySelector(".pixel-grid")).display==="block";
        })''')
        call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
        evaluate('document.querySelector(".image-stage").scrollIntoView({block:"center"}); true')
        screenshot = call("Page.captureScreenshot", {"format": "png"})
        (tmp_path / "viewer-grid.png").write_bytes(base64.b64decode(screenshot["data"]))
        evaluate('$("zoom").value="1"; $("zoom").dispatchEvent(new Event("change")); true')
        assert evaluate('!$("pixelated").checked')
        call("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        assert evaluate('document.documentElement.scrollWidth <= innerWidth')
        screenshot = call("Page.captureScreenshot", {"format": "png"})
        (tmp_path / "viewer-browser.png").write_bytes(base64.b64decode(screenshot["data"]))
        # Open the actual separate labeling window from the workbench.
        call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
        evaluate('qaClick("invalid")')
        evaluate('$("labelPatch").click(); true')
        deadline=time.monotonic()+20
        while True:
            with urlopen(f"http://127.0.0.1:{port}/json",timeout=5) as response:
                targets=[target for target in json.load(response) if target["type"]=="page" and "/label?" in target["url"]]
            if targets:break
            assert time.monotonic()<deadline,"Labeling window did not open"
            time.sleep(.05)
        ws.close()
        ws=websocket.create_connection(targets[0]["webSocketDebuggerUrl"],suppress_origin=True,timeout=40)
        call("Emulation.setDeviceMetricsOverride", {"width":1440,"height":1100,"deviceScaleFactor":1,"mobile":False})
        deadline=time.monotonic()+20
        while not evaluate('typeof editor!=="undefined" && !!editor.frame && !editor.busy'):
            assert time.monotonic()<deadline,"Labeling frame did not load"
            time.sleep(.05)
        assert evaluate('$("backend").value')=="grabcut"
        evaluate('$("radius").value=300; const r=$("canvas").getBoundingClientRect(); $("canvas").dispatchEvent(new MouseEvent("click",{clientX:r.left+r.width/2,clientY:r.top+r.height/2,bubbles:true})); true')
        deadline=time.monotonic()+30
        while not evaluate('!editor.busy && editor.candidates.length>0'):
            assert time.monotonic()<deadline,evaluate('$("error").textContent')
            time.sleep(.05)
        assert not (tmp_path/"manual"/"catalog.json").exists()
        evaluate('$("accept").click(); true')
        assert evaluate('editor.polygons.length')==1
        assert evaluate('editor.dirty && !editor.reviewed')
        evaluate('setTool("edit"); true')
        call("Page.bringToFront",{})
        before_vertices=evaluate('editor.polygons[0].points.map(p=>p.slice())')
        vertex=evaluate('(()=>{const r=document.querySelector("#canvas .vertex").getBoundingClientRect();return {x:r.left+r.width/2,y:r.top+r.height/2}})()')
        call("Input.dispatchMouseEvent",{"type":"mousePressed","x":vertex["x"],"y":vertex["y"],"button":"left","clickCount":1})
        call("Input.dispatchMouseEvent",{"type":"mouseMoved","x":vertex["x"]+5,"y":vertex["y"]+4,"button":"left","buttons":1})
        call("Input.dispatchMouseEvent",{"type":"mouseReleased","x":vertex["x"]+5,"y":vertex["y"]+4,"button":"left","clickCount":1})
        assert evaluate('editor.polygons[0].points.map(p=>p.slice())')!=before_vertices
        evaluate('$("undo").click(); true')
        assert evaluate('editor.polygons[0].points.map(p=>p.slice())')==before_vertices
        evaluate('setTool("background"); for(const p of [[10,10],[100,10],[100,100],[10,100]]){const r=$("canvas").getBoundingClientRect();$("canvas").dispatchEvent(new MouseEvent("click",{clientX:r.left+p[0]*r.width/editor.frame.frame.width,clientY:r.top+p[1]*r.height/editor.frame.frame.height,detail:1,bubbles:true}));} $("finish").click(); true')
        assert evaluate('editor.polygons.map(p=>p.label)')==["roof","background"]
        evaluate('$("save").click(); true')
        deadline=time.monotonic()+15
        while not evaluate('!editor.busy && !!editor.revision'):
            assert time.monotonic()<deadline,evaluate('$("error").textContent')
            time.sleep(.05)
        assert evaluate('!editor.dirty')
        assert (tmp_path/"manual"/"catalog.json").exists()
        assert evaluate('$("error").hidden'),evaluate('$("error").textContent')
        call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
        screenshot=call("Page.captureScreenshot",{"format":"png"})
        (tmp_path/"labeling-browser.png").write_bytes(base64.b64decode(screenshot["data"]))
    finally:
        if ws is not None:
            ws.close()
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
