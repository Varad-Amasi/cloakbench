"""Opt-in browser test using only the cached V1 encoder and a synthetic PNG."""

import os
import socket
import time
from io import BytesIO
from threading import Thread

import numpy as np
import pytest
import uvicorn
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

from backend.app import create_app


@pytest.mark.parametrize("preset,bound", [("low", 2), ("standard", 4), ("high", 8)])
def test_browser(tmp_path, preset, bound):
    source = Image.new("RGB", (512, 512), "#c8c8c8")
    draw = ImageDraw.Draw(source)
    draw.ellipse((100, 100, 350, 350), fill="#b04040")
    draw.rectangle((250, 250, 450, 450), fill="#4060b0")
    source.save(tmp_path / "input.png")
    config = uvicorn.Config(create_app(tmp_path / "app.db"), log_level="warning")
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            with sync_playwright() as p:
                browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
                page = browser.new_page()
                if preset == "low":
                    page.set_viewport_size({"width": 375, "height": 812})
                page.goto(url)
                page.locator("input").set_input_files(tmp_path / "input.png")
                page.locator("select").select_option(preset)
                page.get_by_role("button", name="Protect image").click(timeout=120000)
                link = page.get_by_role("link", name="Download PNG")
                link.wait_for(timeout=180000)
                page.reload()
                link.wait_for()
                assert (
                    page.get_by_alt_text("Amplified difference").evaluate(
                        "async img => { await img.decode(); return img.naturalWidth }"
                    )
                    == 256
                )
                assert page.evaluate("document.body.scrollWidth <= innerWidth")
                artifact = url + link.get_attribute("href")
                original = url + page.get_by_alt_text(
                    "Canonical original"
                ).get_attribute("src")
                with page.expect_download() as download:
                    link.click()
                data = download.value.path().read_bytes()
                assert data == page.request.get(artifact).body()
                with Image.open(BytesIO(data)) as saved:
                    assert saved.mode == "RGB" and saved.size == (256, 256)
                    preview = Image.open(BytesIO(page.request.get(original).body()))
                    assert (
                        0
                        < np.abs(np.array(saved, dtype=int) - np.array(preview)).max()
                        <= bound
                    )
                print(page.locator("article").inner_text())
                assert "RMS" in page.locator("article").inner_text()
                lab = page.get_by_role("button", name="Run Compression Lab")
                if preset == "standard":
                    page.route("**/compression", lambda route: route.abort(), times=1)
                    lab.click()
                    page.get_by_text("Unable to measure", exact=False).wait_for()
                lab.click()
                page.get_by_text("JPEG 75", exact=True).first.wait_for()
                page.locator(".lab select").select_option("T4")
                transformed = page.get_by_alt_text("Transformed protected image")
                assert transformed.get_attribute("src").endswith("/T4/protected")
                assert (
                    transformed.evaluate(
                        "async img => { await img.decode(); return img.naturalWidth }"
                    )
                    == 256
                )
                assert page.locator("tbody tr").count() == 5
                page.get_by_role("button", name="Transform loss").click()
                assert page.get_by_alt_text("Comparison reference").get_attribute(
                    "src"
                ) == link.get_attribute("href")
                assert "4:2:0" in page.locator(".lab").inner_text()
                assert page.evaluate("document.body.scrollWidth <= innerWidth")
                if preset == "standard":
                    assert "SSIM below 0.95" in page.locator("article").inner_text()
                    page.locator(".actions select").first.select_option("low")
                    page.get_by_role("button", name="Run comparison").click()
                    page.get_by_alt_text("Previous method").wait_for()
                    page.get_by_text("Protected · V1 · low", exact=True).wait_for()
                    assert page.get_by_alt_text("Previous method").get_attribute(
                        "src"
                    ) == artifact.removeprefix(url)
                    assert link.get_attribute("href") != artifact.removeprefix(url)
                    page.get_by_role("button", name="Delete files").click()
                    page.get_by_text(
                        "Another job uses this image", exact=False
                    ).wait_for()
                if preset == "low":
                    # Another tab removes the job between the asset and job reads.
                    job_url = artifact.replace("/artifacts/", "/jobs/")

                    def remove_job(route):
                        assert page.request.delete(job_url).status == 204
                        route.continue_()

                    page.route(job_url, remove_job, times=1)
                    page.reload()
                    page.locator("select").wait_for(timeout=4000)
                    assert link.count() == 0
                page.get_by_role("button", name="Delete files").click()
                page.locator("input").wait_for()
                assert page.request.get(artifact).status == 404
                assert page.request.get(original).status == 404
                if preset == "high":
                    page.route("**/api/capabilities", lambda route: route.abort())
                    page.add_init_script(
                        "Object.defineProperty(window, 'localStorage', {get() {throw Error('blocked')}})"
                    )
                    page.reload()
                    page.locator("input").set_input_files(tmp_path / "input.png")
                    page.locator("select").wait_for(timeout=5000)
                    page.get_by_role("button", name="Protect image").click(timeout=6000)
                    link.wait_for()
                    page.get_by_role("button", name="Delete files").click()
                    page.locator("input").wait_for()
                browser.close()
        finally:
            server.should_exit = True
            thread.join()
