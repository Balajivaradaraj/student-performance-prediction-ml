import csv
import io
import unittest
from app import app
from schema import fields_for

def defaults(mode):
    return {k: v["default"] for k, v in fields_for(mode).items()}

class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_dashboard(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Student performance prediction", r.data)

    def test_config_and_metrics(self):
        r = self.client.get("/api/config")
        self.assertEqual(r.status_code, 200)
        m = r.json["metrics"]
        self.assertEqual(m["dataset"]["records"], 395)
        self.assertEqual(m["dataset"]["test"], 79)
        self.assertNotIn("G1", r.json["modes"]["early"]["fields"])
        self.assertIn("G2", r.json["modes"]["grades"]["fields"])
        self.assertLess(m["modes"]["grades"]["test"]["mae"], m["modes"]["grades"]["baseline"]["mae"])

    def test_single_both_modes(self):
        for mode in ("early", "grades"):
            with self.subTest(mode=mode):
                result = self.client.post("/api/predict", json={"mode":mode,"inputs":defaults(mode)})
                self.assertEqual(result.status_code,200)
                self.assertGreaterEqual(result.json["predicted_grade"], 0)
                self.assertLessEqual(result.json["predicted_grade"], 20)
                self.assertIn("test_mae",result.json)

    def test_invalid_grade(self):
        d = defaults("grades"); d["G1"] = 21
        r = self.client.post("/api/predict", json={"mode":"grades","inputs":d})
        self.assertEqual(r.status_code,400)

    def test_reject_missing_and_wrong_type(self):
        for key,value in [("studytime", True), ("G1", "12"), ("internet", "maybe"), ("failures", 4)]:
            d=defaults("grades"); d[key]=value
            r=self.client.post("/api/predict",json={"mode":"grades","inputs":d})
            self.assertEqual(r.status_code,400)
        d=defaults("grades"); del d["G1"]
        self.assertEqual(self.client.post("/api/predict",json={"mode":"grades","inputs":d}).status_code,400)
        self.assertEqual(self.client.post("/api/predict",json={"mode":[],"inputs":{}}).status_code,400)

    def test_batch_matches_individual(self):
        for mode in ("early","grades"):
            sample=self.client.get("/api/sample/"+mode)
            self.assertEqual(sample.status_code,200)
            r=self.client.post("/api/batch",data={"mode":mode,"file":(io.BytesIO(sample.data),"sample.csv")})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json["count"],2)
            single=self.client.post("/api/predict",json={"mode":mode,"inputs":defaults(mode)})
            self.assertEqual(single.json["predicted_grade"],r.json["rows"][0]["predicted_grade"])

    def test_batch_bad_header(self):
        r=self.client.post("/api/batch",data={"mode":"grades","file":(io.BytesIO(b"unknown\n1\n"),"sample.csv")})
        self.assertEqual(r.status_code,400)

    def test_batch_invalid_row(self):
        sample=self.client.get("/api/sample/grades").data.decode()
        rows=list(csv.DictReader(io.StringIO(sample))); rows[0]["G1"]="99"
        s=io.StringIO(); w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        r=self.client.post("/api/batch",data={"mode":"grades","file":(io.BytesIO(s.getvalue().encode()),"sample.csv")})
        self.assertEqual(r.status_code,400)
        self.assertIn("Row 2",r.json["error"])

    def test_invalid_request(self):
        self.assertEqual(self.client.post("/api/predict",data="not JSON").status_code,400)

if __name__ == "__main__":
    unittest.main()
