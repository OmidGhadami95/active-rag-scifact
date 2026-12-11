"""Measure online latency on a fixed 30-claim development sample repeated three times."""
from pathlib import Path
import json, random, time, socket, hashlib
from collections import Counter
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

ROOT=Path('/home/oghad001/cs882_active_rag_scifact')
PILOT=ROOT/'results/module4_rag_pilot_20261113_180155'
SEED=42
LABELS=['SUPPORT','CONTRADICT','NOT_ENOUGH_INFO']
THRESHOLDS=[0.,.5,.7,.8,.9,.95,.99,.995,.999,.9995,.9999,1.000001]

def read(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def gold(row):
    values={e['label'] for groups in row['evidence'].values() for e in groups}
    assert len(values)<=1, 'Mixed document labels need explicit handling'
    return next(iter(values)) if values else 'NOT_ENOUGH_INFO'

def metrics(rows):
    f1=[]
    for label in LABELS:
        tp=sum(r['gold']==label and r['prediction']==label for r in rows)
        fp=sum(r['gold']!=label and r['prediction']==label for r in rows)
        fn=sum(r['gold']==label and r['prediction']!=label for r in rows)
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return dict(n=len(rows),accuracy=sum(r['gold']==r['prediction'] for r in rows)/len(rows),
        macro_f1=float(np.mean(f1)),per_class_f1=dict(zip(LABELS,f1)),
        prediction_counts=dict(Counter(r['prediction'] for r in rows)))

def main():
    assert torch.cuda.is_available(), 'Run inside a scheduled GPU allocation'
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    original=json.loads((PILOT/'config.json').read_text())
    run=ROOT/'results'/time.strftime('module8_v100_timing_%Y%m%d_%H%M%S')
    run.mkdir(parents=True,exist_ok=False)
    progress = sorted(read(ROOT / "data/claims_dev.jsonl"), key=lambda row: row["id"])
    assert len(progress) == 300 and len({row["id"] for row in progress}) == 300
    timing_rng = random.Random(44)
    fixed_sample = timing_rng.sample(progress, 30)
    progress = []
    for repeat in range(3):
        ordered = list(fixed_sample)
        timing_rng.shuffle(ordered)
        progress.extend(ordered)
    calibration = []
    excluded = set()
    corpus=read(ROOT/'data/corpus.jsonl')
    chunks=json.loads((PILOT/'chunks.json').read_text())
    doc_map=np.asarray(chunks['document_index'])
    embeddings=np.load(PILOT/'chunk_embeddings.npy')
    etok=AutoTokenizer.from_pretrained(original['retriever']['local_path'],local_files_only=True)
    encoder=AutoModel.from_pretrained(original['retriever']['local_path'],local_files_only=True).to('cuda').eval()
    tok=AutoTokenizer.from_pretrained(original['model']['local_path'],local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(original['model']['local_path'],local_files_only=True,
        torch_dtype=torch.float32,device_map="auto", max_memory={i: int(torch.cuda.get_device_properties(i).total_memory * 0.76) for i in range(torch.cuda.device_count())},low_cpu_mem_usage=True,attn_implementation='eager').eval()
    answer_ids=[tok.encode(c,add_special_tokens=False) for c in 'ABC']
    assert all(len(x)==1 for x in answer_ids)
    answer_ids=[x[0] for x in answer_ids]

    def retrieve(claim):
        inputs=etok([claim],padding=True,truncation=True,max_length=256,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            states=encoder(**inputs).last_hidden_state
            mask=inputs['attention_mask'].unsqueeze(-1)
            pooled=(states*mask).sum(1)/mask.sum(1).clamp(min=1)
            vector=torch.nn.functional.normalize(pooled,dim=1).cpu().numpy()[0]
        order=np.argsort(-(embeddings@vector))
        docs=[]
        for chunk_id in order:
            d=int(doc_map[chunk_id])
            if d not in docs:docs.append(d)
            if len(docs)==3:break
        return docs

    def predict(claim,docs=None):
        user='Claim: '+claim
        if docs is not None:
            evidence=[]
            for d in docs:
                doc=corpus[d]
                content=doc['title']+'\n'+' '.join(doc['abstract'])
                content=tok.decode(tok.encode(content,add_special_tokens=False)[:384])
                evidence.append(f"Document {doc['doc_id']}:\n{content}")
            user+='\n\nRetrieved abstracts:\n'+'\n\n'.join(evidence)
        prompt=tok.apply_chat_template([dict(role='system',content=original['instruction']),
            dict(role='user',content=user)],tokenize=False,add_generation_prompt=True)
        inputs=tok(prompt,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            logits=model(**inputs,use_cache=False).logits[0,-1].float()
            assert torch.isfinite(logits).all().item(), 'Nonfinite logits'
            scores=torch.softmax(logits[answer_ids],dim=0).cpu().tolist()
        return dict(prediction=LABELS[int(np.argmax(scores))],probabilities=dict(zip(LABELS,scores)),
            confidence=max(scores),prompt_tokens=int(inputs.input_ids.shape[1]))

    config=dict(original,seed=SEED,phase='Module 8: repeated timing',
        purpose='Same random 30 development claims repeated three times',
        sample_ids=[r['id'] for r in calibration+progress],source_pilot_directory=str(PILOT),
        calibration_ids=[r['id'] for r in calibration],progress_ids=[r['id'] for r in progress],
        excluded_pilot_ids=sorted(excluded),thresholds=THRESHOLDS,
        threshold_rule='Fixed threshold 0.995 selected on TRAIN',
        split_limitations='Three independently ordered repeats of a fixed sample; no threshold tuning',
        backend='NumPy exact cosine search over saved normalized MiniLM chunks',
        gpu=torch.cuda.get_device_name(0),hostname=socket.gethostname(),
        torch=torch.__version__,transformers=transformers.__version__,
        inference_dtype='float32; TF32 disabled',batch_size=1,training_epochs=0,
        timing='Synchronized online wall clock includes tokenization, query embedding/search when triggered, and all classifier passes; excludes checkpoint/corpus loading and warmup',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (run/'config.json').write_text(json.dumps(config,indent=2))
    # Warm both prompt lengths and query encoding before measuring any condition.
    warm_docs=retrieve(progress[0]['claim'])
    predict(progress[0]['claim']);predict(progress[0]['claim'],warm_docs)
    for gpu_index in range(torch.cuda.device_count()): torch.cuda.synchronize(gpu_index)
    print('RUN_DIRECTORY',run,flush=True)
    sweep = []
    threshold = 0.995
    config['selected_threshold']=threshold
    (run/'config.json').write_text(json.dumps(config,indent=2))
    print('SELECTED_THRESHOLD',threshold,flush=True)
    results=[]
    order_rng=random.Random(SEED+1)
    with (run/'progress_predictions.jsonl').open('w') as out:
        for index,row in enumerate(progress):
            modes=['no_retrieval','standard_rag','active_rag'];order_rng.shuffle(modes)
            for mode in modes:
                docs=None;initial=None;total_tokens=0;passes=0
                for gpu_index in range(torch.cuda.device_count()): torch.cuda.synchronize(gpu_index);started=time.perf_counter()
                if mode=='active_rag':
                    initial=predict(row['claim']);passes=1;total_tokens=initial['prompt_tokens']
                    if initial['confidence']<threshold:
                        docs=retrieve(row['claim']);pred=predict(row['claim'],docs)
                        passes+=1;total_tokens+=pred['prompt_tokens']
                    else:pred=initial
                else:
                    if mode=='standard_rag':docs=retrieve(row['claim'])
                    pred=predict(row['claim'],docs);total_tokens=pred['prompt_tokens'];passes=1
                for gpu_index in range(torch.cuda.device_count()): torch.cuda.synchronize(gpu_index);elapsed=time.perf_counter()-started
                found={corpus[d]['doc_id'] for d in docs} if docs is not None else set()
                gold_docs={int(d) for d in row['evidence']}
                record=dict(pred,id=row['id'],claim=row['claim'],gold=gold(row),condition=mode,
                    retrieved=docs is not None,retrieved_doc_ids=sorted(found),
                    total_prompt_tokens=total_tokens,model_passes=passes,online_seconds=elapsed,
                    initial_confidence=initial['confidence'] if initial else None,
                    evidence_recall_at_3=len(found&gold_docs)/len(gold_docs) if gold_docs and docs is not None else None)
                out.write(json.dumps(record)+'\n');out.flush();results.append(record)
            print('PROGRESS',index+1,'/90',flush=True)
    summary={}
    for mode in ['no_retrieval','standard_rag','active_rag']:
        rows=[r for r in results if r['condition']==mode]
        entry=metrics(rows)
        entry.update(retrieval_rate=float(np.mean([r['retrieved'] for r in rows])),
            mean_total_prompt_tokens=float(np.mean([r['total_prompt_tokens'] for r in rows])),
            mean_online_seconds=float(np.mean([r['online_seconds'] for r in rows])),
            median_online_seconds=float(np.median([r['online_seconds'] for r in rows])))
        recalls=[r['evidence_recall_at_3'] for r in rows if r['evidence_recall_at_3'] is not None]
        entry['document_recall_at_3']=float(np.mean(recalls)) if recalls else None
        entry['recall_denominator']=len(recalls)
        summary[mode]=entry
    by_mode={mode:{r['id']:r for r in results if r['condition']==mode} for mode in summary}
    active_inconsistencies=[i for i,b in by_mode['no_retrieval'].items()
        if by_mode['active_rag'][i]['prediction']!=(by_mode['standard_rag'][i]['prediction']
            if by_mode['active_rag'][i]['retrieved'] else b['prediction'])]
    examples=[]
    for i,b in by_mode['no_retrieval'].items():
        r=by_mode['standard_rag'][i];a=by_mode['active_rag'][i]
        if b['prediction']!=r['prediction'] or a['prediction']!=r['prediction']:
            examples.append(dict(id=i,claim=b['claim'],gold=b['gold'],no_retrieval=b['prediction'],
                standard_rag=r['prediction'],active_rag=a['prediction'],baseline_confidence=b['confidence'],
                active_retrieved=a['retrieved'],doc_recall=r['evidence_recall_at_3']))
    report=dict(summary=summary,selected_threshold=threshold,calibration_sweep=sweep,
        active_consistency_mismatch_ids=active_inconsistencies,examples=examples,config=config)
    (run/'summary.json').write_text(json.dumps(summary,indent=2))
    (run/'report_evidence.json').write_text(json.dumps(report,indent=2))
    print('MODULE5_RESULTS_BEGIN',flush=True)
    print(json.dumps(report,indent=2),flush=True)
    print('MODULE5_RESULTS_END',flush=True)
    print('Completed. Preserve this directory:',run,flush=True)

if __name__=='__main__':main()
