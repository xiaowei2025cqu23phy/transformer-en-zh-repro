"""Freeze the architecture comparison protocol without training or inspecting test predictions."""
from corpus import ROOT,DATA,load,sha,dump,now
from pathlib import Path
import shutil,json,math
DEST=ROOT/"classics"
if __name__=="__main__":
    run=ROOT/"runs"/"完整"
    cfg=load(run/"config.json")
    assert not (DEST/"runs").exists() and not (ROOT/"classics_plan.json").exists()
    DEST.mkdir(exist_ok=True)
    audit=load(DATA/"audit.json")
    lock=load(ROOT/"locked.json")
    assert sha(ROOT/"locked.json")=="f1ec4e37892df22a56dca6a0fac12927602c59761515b11ec479c34cb45e60cc"
    assert lock["test_sha256"]==sha(DATA/"test.jsonl")
    for f,h in lock["scripts"].items():assert sha(ROOT/f)==h
    for f in ["corpus.py","scoring.py"]:shutil.copyfile(ROOT/f,DEST/f)
    (DEST/"data").mkdir(exist_ok=True)
    train_files=["train.jsonl","val.jsonl","tokenizer.json","audit.json","vocab.json"]
    for f in train_files:shutil.copyfile(DATA/f,DEST/"data"/f)
    assert not (DEST/"data"/"test.jsonl").exists()
    hp={k:cfg[k] for k in ["d_model","dropout","target_weights_tied","pretrained","batch","adam_betas","adam_eps","peak_lr","warmup_steps",
        "lr_schedule","clip_norm","label_smoothing","precision","device","decode_batch","beam","length_penalty","max_output","blocked",
        "score","selection","steps_per_epoch","source_vocab","target_vocab"]}
    hp.update(seed=42,min_epochs=30,max_epochs=30,patience=30,teacher_forcing=True)
    assert hp["steps_per_epoch"]==math.ceil(audit["splits"]["train"]["pairs"]/hp["batch"])==200
    d=256
    embed=(hp["source_vocab"]+hp["target_vocab"])*d
    gates=lambda i:3*d*(i+d+2)
    gru=embed+2*(gates(d)+gates(2*d))+2*gates(d)+3*(2*d+1)*d+2*d*d+(3*d+1)*d+3*(2*d)
    conv=embed+8*(3*d+1)*2*d+4*2*d*d+12*2*d
    assert gru==5169152 and conv==5364224
    models=dict(GRU=dict(family="RNN",parameters=gru,encoder_layers=2,decoder_layers=2,hidden_per_direction=d,
                         encoder="bidirectional reset-after GRU",decoder="causal GRU with scaled Luong-style attention, normalized output",attention="one head, learned Q,K, memory values"),
                CNN=dict(family="CNN",parameters=conv,encoder_layers=4,decoder_layers=4,kernel_size=3,
                         encoder="centered GLU convolution",decoder="left-padded causal GLU convolution, attention at every layer",attention="one head, learned Q,K, memory values",positions="fixed sinusoids"))
    content=dict(created_utc=now(),scope="English to Chinese, two independent baselines, one test lock after both finish",models=models,
         hyperparameters=hp,data_sha256={f:sha(DATA/f) for f in train_files+["test.jsonl"]},main_lock_sha256=sha(ROOT/"locked.json"),
         main_training_sources=lock["scripts"],splits={k:{i:v[i] for i in ["pairs","groups","distinct_refs"]} for k,v in audit["splits"].items()},
         control="Original Transformer seed 2026, unchanged. Both new models seed 42. No comparison of the original scores used for fitting.",
         benchmark="8 FP32 training steps, synthetic correctness checks and a dev decode smoke check. Discard benchmark weights.",
         budget="Exactly 30 epochs each, 200 steps per epoch, no failed or test-based reselection. One best checkpoint per model.",
         rule="Do not alter a completed fit. Only resolve implementation errors or nonfinite training with a separate logged amendment before any final test.",
         test="Use a single exclusive run marker for both models. Deploy the identical test JSONL in classics/data only after joint locking. Existing parent test data and results are not used in training.",
         samples="Reuse the original eight fixed positions and the predetermined question.")
    dump(ROOT/"classics_plan.json",content)
    shutil.copyfile(ROOT/"classics_plan.json",DEST/"plan.json")
    (DEST/"plan.sha256").write_bytes((sha(DEST/"plan.json")+"  plan.json\n").encode("ascii"))
    print(content["created_utc"],sha(DEST/"plan.json"),gru,conv)
