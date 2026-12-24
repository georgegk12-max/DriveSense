"""Exercise dashboards in an isolated Git snapshot with synthetic telemetry."""

import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

if __name__ == "__main__" and len(sys.argv) == 1:
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="drivesense-ui-") as work:
        subprocess.run(
            ["git", "checkout-index", "-a", "--prefix=" + work + "/"],
            check=True,
            cwd=root,
        )
        subprocess.run(
            [sys.executable, "tools/check_dashboard.py", "--isolated"],
            cwd=work,
            check=True,
        )
    sys.exit(0)

if (
    __name__ != "__main__"
    or sys.argv[1:] != ["--isolated"]
    or (Path.cwd() / ".git").exists()
):
    raise RuntimeError("Run python tools/check_dashboard.py without arguments")
sys.path.insert(0, str(Path.cwd()))
import uvicorn
from playwright.sync_api import sync_playwright

import database
import server
import simulator
from ai import live_demo


def serve(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    srv = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    threading.Thread(target=srv.run, kwargs={"sockets": [sock]}, daemon=True).start()
    for _ in range(300):
        if srv.started:
            return "http://127.0.0.1:" + str(sock.getsockname()[1])
        time.sleep(0.1)
    raise RuntimeError("Server failed")


random.seed(42)
car = simulator.VehicleSimulator()
for _ in range(25):
    database.save_telemetry(car.generate_data())
url = serve(server.app)
demo = serve(live_demo.app)
errors = []
with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 940})
    page.set_default_timeout(6000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "response",
        lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None,
    )
    database.save_telemetry(car.generate_data())
    page.goto(url)
    page.wait_for_timeout(1200)
    print("OVERVIEW", page.locator("body").inner_text()[:280].encode("ascii", "ignore"))
    page.screenshot(path="overview.png")
    for name in ["telemetry", "performance", "diagnostics", "storage", "trips"]:
        page.click('[data-page="' + name + '"]')
        page.wait_for_timeout(300)
        print(name, errors)
        if name == "telemetry":
            page.fill("#sensorSearch", "coolant")
        if name == "diagnostics":
            page.click("#refreshEvents")
        if name == "storage":
            page.click("#refreshStorage")
    database.save_telemetry(car.generate_data())
    page.click("#startTripButton")
    page.wait_for_timeout(400)
    for _ in range(5):
        database.save_telemetry(car.generate_data())
    page.click("#endTripButton")
    page.click("#refreshTrips")
    page.wait_for_selector("#exportTrip[href]")
    assert page.request.get(page.locator("#exportTrip").evaluate("a => a.href")).ok
    page.wait_for_timeout(600)
    print("trips", page.locator("#tripMessage").inner_text(), errors)
    for path in ["/historical", "/prediction"]:
        page.goto(url + path)
        page.click("#refreshButton")
        page.wait_for_timeout(500)
        print(
            path,
            page.locator("body").inner_text()[:350].encode("ascii", "ignore"),
            errors,
        )
    page.goto(demo)
    page.click('button:has-text("Start")')
    page.select_option("#speedSelect", "10")
    for mode in [
        "low_voltage",
        "high_voltage",
        "sensor_failure",
        "normal",
        "overheating",
    ]:
        page.click('[data-mode="' + mode + '"]')
        page.evaluate("() => commandQueue")
        live = page.request.get(demo + "/api/live/status").json()
        assert live["running"] and live["simulation_speed"] == 10
        assert live["mode"] == mode
        page.wait_for_timeout(300)
    page.wait_for_function(
        "document.querySelector('#warningTitle').textContent.includes('PREDICTIVE WARNING')",
        timeout=30000,
    )
    print(
        "demo",
        page.locator("body").inner_text()[:450].encode("ascii", "ignore"),
        errors,
    )
    page.screenshot(path="demo.png")
    page.click('button:has-text("Pause")')
    page.click('button:has-text("Reset")')
    page.evaluate("() => commandQueue")
    reset = page.request.get(demo + "/api/live/status").json()
    assert reset["mode"] == "normal" and not reset["running"]
    browser.close()
    assert not errors, errors
    print("Browser checks passed")
