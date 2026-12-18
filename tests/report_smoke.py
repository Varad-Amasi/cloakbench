"""Opt-in dashboard check against the local Phase 3 evidence, without editing."""

import os
import socket
from threading import Thread

import uvicorn
from playwright.sync_api import sync_playwright

from backend.app import create_app
from backend.worker import ROOT
from evaluation.benchmark import verified_rows


def test_local_report(tmp_path):
    from shutil import copytree

    source = ROOT / "runtime/phase3/p3-shapes"
    rows = verified_rows(source)
    copytree(source, tmp_path / "phase3/p3-shapes")
    server = uvicorn.Server(
        uvicorn.Config(create_app(tmp_path / "test.db", object), log_level="error")
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
                page = browser.new_page(viewport={"width": 375, "height": 812})
                page.goto(address)
                page.locator(".nav-tab:visible", has_text="Research").click()
                page.get_by_label("Run / configuration").select_option("p3-shapes")
                page.get_by_text("24 planned", exact=False).wait_for()
                with page.expect_download() as download:
                    page.get_by_text("Full CSV").click()
                assert len(download.value.path().read_text().splitlines()) == 25
                page.get_by_role("tab", name="Trial details").click()
                assert page.locator(".research tbody tr").count() == len(rows)
                assert page.locator(".research a[target]").count() == sum(
                    r["status"] == "generated" for r in rows
                )
                page.get_by_label("method", exact=True).select_option("C3")
                assert page.locator(".research tbody tr").count() == 8
                assert page.evaluate("document.body.scrollWidth <= innerWidth")
                browser.close()
        finally:
            server.should_exit = True
            thread.join()
