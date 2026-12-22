"""Явный запуск через pytest. Пишет только результаты в CHECK_DIR или docs/testing."""
import csv
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from django.urls import reverse
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, make_classification

from apps.sandbox.models import SandboxRun
from ml_core.training import MODELS

OUT = Path(os.environ.get("CHECK_DIR", "docs/testing"))


def queries():
    for i in range(20):
        yield "gradient_descent_calculate", dict(learning_rate=round(.01*(i+1), 2),
                                                iterations=20*(i+1), initial_w=0, initial_b=0)
        yield "classification_calculate", dict(threshold=round(.025+i*.05, 2))
        yield "knn", dict(k=i+1, noise=round(.1+.02*i, 2), dataset=["moons","blobs"][i%2],
                          weights=["distance","uniform"][i//2%2])
        yield "kmeans", dict(mode=["plane","map"][i%2], k=2+i//2%9, step=i,
                             init=["random","k-means++"][i//2%2])


def get(client, url, params):
    start = perf_counter()
    r = client.get(url, params, HTTP_HX_REQUEST="true")
    elapsed = 1000*(perf_counter()-start)
    assert r.status_code == 200 and not r.context.get("error")
    assert not getattr(r.context.get("form"),"errors",None)
    assert b"<html" not in r.content.lower()
    return elapsed


def upload(client, df):
    raw = df.to_csv(index=False).encode()
    assert len(raw) < 5*1024**2
    r = client.post(reverse("sandbox"), {"file": SimpleUploadedFile("sample.csv",raw)})
    assert r.status_code == 302
    return r.url


def fit(client, url, task, model):
    params = dict(target_column="target", task_type=task, model_name=model, test_size="0.20")
    start = perf_counter()
    r = client.post(url, params)
    elapsed = (perf_counter()-start)*1000
    assert r.status_code == 302 and client.get(r.url).status_code == 200
    return SandboxRun.objects.latest("pk"), elapsed


@pytest.fixture
def student(db, client, django_user_model, settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path
    client.force_login(django_user_model.objects.create_user(username="tester"))
    OUT.mkdir(exist_ok=True,parents=True)
    return client


def test_timings(student):
    rows = []
    for name, params in queries():
        url = reverse("demos:" + name)
        with override_settings(CACHES={"default":{"BACKEND":"django.core.cache.backends.dummy.DummyCache"}}):
            cold = get(student,url,params)
        cache.clear()
        get(student,url,params)
        warm = get(student,url,params)
        rows.append((name,json.dumps(params,sort_keys=True),cold,warm))
    with (OUT/"timings.csv").open("w",encoding="utf-8",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["demo","params","uncached_ms","cached_ms"])
        writer.writerows(rows)
    for demo in dict.fromkeys(r[0] for r in rows):
        pairs=[r for r in rows if r[0]==demo]
        assert len(set(r[1] for r in pairs))==20
        print(demo,[(median(r[j] for r in pairs),max(r[j] for r in pairs)) for j in (2,3)])
    x,y=make_classification(n_samples=10000,n_features=10,n_informative=6,random_state=42)
    df=pd.DataFrame(x,columns=[f"x{i}" for i in range(10)])
    df["target"]=y
    url=upload(student,df)
    times=[]
    for _ in range(5):
        row,elapsed=fit(student,url,"classification","LogisticRegression")
        assert row.results["train"]==8000 and row.results["test"]==2000
        times.append(elapsed)
    (OUT/"sandbox_ms.json").write_text(json.dumps(times),encoding="utf-8")
    print("sandbox",median(times),max(times))


def test_validation(student):
    scores={}
    for key,loader,task in [("iris",load_iris,"classification"),
                            ("breast_cancer",load_breast_cancer,"classification"),
                            ("diabetes",load_diabetes,"regression")]:
        table={}
        url=upload(student,loader(as_frame=True).frame)
        for model in MODELS[task]:
            run,_=fit(student,url,task,model)
            table[model]=run.metrics
            assert run.random_state==42
            if len(table)>1:
                assert reference==run.baseline_metrics
            reference=run.baseline_metrics
        table[run.results["baseline"]]=reference
        scores[key]=table
        metric="F1" if task=="classification" else "RMSE"
        values=[r[metric] for r in table.values()]
        fig,ax=plt.subplots(figsize=(8,2.7),layout="constrained")
        bars=ax.barh(list(table),values,color=["#285cb4"]*3+["#8795a7"],height=.58)
        ax.bar_label(bars,fmt="%.4f",padding=5)
        ax.set_xlim(0,max(values)*1.24)
        ax.invert_yaxis()
        ax.set_title(key.replace("_"," ").title()+"  /  "+metric+
                     ("  ·  больше лучше" if metric=="F1" else "  ·  меньше лучше"),loc="left")
        ax.spines[["top","right","left"]].set_visible(False)
        fig.savefig(OUT/(key+".png"),dpi=160)
        plt.close(fig)
    (OUT/"metrics.json").write_text(json.dumps(scores,indent=2,ensure_ascii=False),encoding="utf-8")
