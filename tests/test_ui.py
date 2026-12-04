import json
import threading
import urllib.error
import urllib.request

import pytest

from valuation.io import write_sample


def _req(url: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


def test_ui_server_html_price_csv_and_stress_endpoints(tmp_path):
    from valuation.ui import create_server

    srv = create_server(host="127.0.0.1", port=0, seed=7, n_fit=1200)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        status, ctype, html = _req(f"{base}/")
        assert status == 200 and "text/html" in ctype
        assert "Illiquid Bond Valuation" in html
        assert "https://" not in html and "http://" not in html
        for fid in ("f-mat", "f-cpn", "f-freq", "f-basis", "f-rating", "f-sector",
                    "f-size", "f-sec", "f-days", "f-trades", "f-shift", "f-alpha", "f-mode"):
            assert fid in html
        assert "addEventListener('change'" in html or 'addEventListener("change"' in html
        assert "setActiveBtn" in html and "btn-illiquid" in html and "btn-liquid" in html

        status, _, body = _req(f"{base}/api/state")
        state = json.loads(body)
        assert status == 200 and len(state["sample_bonds"]) > 0

        base_payload = {
            "maturity": "2032-06-15", "coupon": 0.085, "freq": 2, "basis": "30E/360",
            "rating": "A", "sector": "NBFC", "issue_size_cr": 400, "secured": 1,
            "days_since_trade": 90, "trades_30d": 1, "curve_shift_bps": 0.0,
            "alpha": 0.10, "mode": "weighted",
        }
        status, _, body = _req(f"{base}/api/price", base_payload)
        priced = json.loads(body)
        assert status == 200
        assert priced["price_lo"] <= priced["price_pt"] <= priced["price_hi"]
        assert 0.0 <= priced["spread_lo_bps"] <= priced["spread_pt_bps"] <= priced["spread_hi_bps"]
        assert priced["modified_duration"] > 0 and len(priced["liquidity_sweep"]) >= 4

        _, _, body_act = _req(f"{base}/api/price", {**base_payload, "basis": "ACT/365F"})
        priced_act = json.loads(body_act)
        assert priced_act["accrued"] != priced["accrued"]

        _, _, body_ccc = _req(f"{base}/api/price", {**base_payload, "rating": "CCC"})
        priced_ccc = json.loads(body_ccc)
        assert priced_ccc["spread_pt_bps"] > priced["spread_pt_bps"]

        csv_path = tmp_path / "sample.csv"
        write_sample(str(csv_path), n=40, n_labelled=0)
        status, _, body = _req(f"{base}/api/csv", {"csv": csv_path.read_text()})
        csv_res = json.loads(body)
        assert status == 200 and len(csv_res["rows"]) == 40

        bad_csv = csv_path.read_text().replace("0.0", "8.5", 1)
        with pytest.raises(urllib.error.HTTPError) as err:
            _req(f"{base}/api/csv", {"csv": bad_csv})
        assert err.value.code == 400 and "line " in err.value.read().decode("utf-8")

        status, _, body = _req(f"{base}/api/stress", {"regime": "stress", "n_fresh": 150})
        st = json.loads(body)
        assert status == 200 and "coverage_before_recalibration" in st and "coverage_after_recalibration" in st
    finally:
        srv.shutdown()
        srv.server_close()

