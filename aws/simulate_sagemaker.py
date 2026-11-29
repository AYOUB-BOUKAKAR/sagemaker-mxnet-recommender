"""Simulation locale d'un endpoint SageMaker : memes etapes, meme contrat (serve, /ping, /invocations, /opt/ml/model).
Usage (python de l'hote, stdlib seulement) : python aws/simulate_sagemaker.py
"""
import json, os, shutil, statistics, subprocess, sys, tarfile, time, urllib.request, urllib.error

IMAGE = "reco-serve"
NAME = "sm-sim"
URL = "http://localhost:8080"
N = 200


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            code, out = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        code, out = e.code, json.loads(e.read())
    return code, out, (time.time() - t0) * 1000


def main():
    # 1. "S3" -> /opt/ml/model : on extrait model.tar.gz comme SageMaker le fait
    d = os.path.abspath("sm_sim_model")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with tarfile.open("model.tar.gz") as t:
        t.extractall(d)
    print("model.tar.gz extrait :", sorted(os.listdir(d)))

    # 2. demarrage du conteneur avec l'argument 'serve'
    sh(["docker", "rm", "-f", NAME])
    r = sh(["docker", "run", "-d", "--name", NAME, "-p", "8080:8080", "-v", f"{d}:/opt/ml/model", IMAGE, "serve"])
    if r.returncode != 0:
        sys.exit("docker run a echoue : " + r.stderr)
    try:
        # 3. attente du /ping (SageMaker fait pareil avant d'envoyer du trafic)
        t0 = time.time()
        while True:
            try:
                if call("/ping")[0] == 200:
                    break
            except Exception:
                pass
            if time.time() - t0 > 60:
                sys.exit("le conteneur ne repond pas au /ping")
            time.sleep(1)
        print(f"/ping OK apres {time.time() - t0:.1f}s")

        # 4. cas limites
        checks = {
            "recommend user connu": call("/invocations", {"task": "recommend", "user": 3, "k": 5}),
            "recommend user inconnu (cold start)": call("/invocations", {"task": "recommend", "user": 99999, "k": 5}),
            "predict": call("/invocations", {"task": "predict", "user": 3, "item": 49}),
            "predict film inconnu": call("/invocations", {"task": "predict", "user": 3, "item": 99999}),
            "requete invalide (attendu 400)": call("/invocations", {"task": "predict", "user": 3}),
            "task inconnue (attendu 400)": call("/invocations", {"task": "xyz"}),
        }
        for k, v in checks.items():
            print(f"{k:38s} -> HTTP {v[0]}")

        # 5. latence
        lat, err = [], 0
        for i in range(N):
            if i % 2:
                c, _, ms = call("/invocations", {"task": "recommend", "user": i % 943, "k": 10})
            else:
                c, _, ms = call("/invocations", {"task": "predict", "user": i % 943, "item": (i * 7) % 1682})
            lat.append(ms)
            err += c != 200
        lat.sort()
        res = {"requetes": N, "erreurs": err, "p50_ms": round(statistics.median(lat), 1),
               "p95_ms": round(lat[int(N * 0.95) - 1], 1), "p99_ms": round(lat[int(N * 0.99) - 1], 1),
               "max_ms": round(lat[-1], 1)}
        print("\nlatence (client local -> conteneur) :", res)
        os.makedirs("reports", exist_ok=True)
        json.dump(res, open("reports/simulation.json", "w"), indent=2)
    finally:
        # 6. suppression de l'endpoint
        sh(["docker", "rm", "-f", NAME])
        shutil.rmtree(d, ignore_errors=True)
        print("conteneur supprime")


if __name__ == "__main__":
    main()