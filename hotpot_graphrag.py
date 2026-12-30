import json, random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open('hotpot_dev_distractor_v1.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
random.seed(42)
samples = random.sample(data, 300)
LAMBDA = 0.5

def build_graph(sample):
    q = sample['question']
    gold = set((t, i) for t, i in sample['supporting_facts'])
    nodes = []
    for title, sents in sample['context']:
        for sid, sent in enumerate(sents):
            nodes.append({'id': len(nodes), 'title': title,
                          'sent_id': sid, 'text': sent,
                          'is_gold': (title, sid) in gold})
    corpus = [q] + [n['text'] for n in nodes]
    vec = TfidfVectorizer(stop_words='english')
    X = vec.fit_transform(corpus)
    q_vec = X[0].toarray().ravel()
    p_vecs = X[1:]
    scores = cosine_similarity(X[0], p_vecs)[0]
    for n, sc in zip(nodes, scores):
        n['score'] = float(sc)

    edges = set()
    by_title = {}
    for n in nodes:
        by_title.setdefault(n['title'], []).append(n)
    for ns in by_title.values():
        ns = sorted(ns, key=lambda x: x['sent_id'])
        for i in range(len(ns) - 1):
            edges.add((ns[i]['id'], ns[i+1]['id'], 'adj'))
    titles = list(by_title.keys())
    for n in nodes:
        low = n['text'].lower()
        for t in titles:
            if t != n['title'] and t.lower() in low:
                best = max(by_title[t], key=lambda x: x['score'])
                edges.add((n['id'], best['id'], 'mention'))

    analyzer = vec.build_analyzer()
    fnames = vec.get_feature_names_out()
    q_terms = set(analyzer(q.lower()))
    q_w = {fnames[i]: float(q_vec[i])
           for i in X[0].nonzero()[1] if fnames[i] in q_terms}
    q_total = sum(q_w.values()) + 1e-9
    for n in nodes:
        terms = set(analyzer(n['text'].lower()))
        n['q_cov'] = terms & q_terms
        n['q_w_cov'] = sum(q_w[t] for t in n['q_cov'])
    return nodes, edges, p_vecs, q_w, q_total, gold

def eval_path(path_nodes, gold):
    covered = {(n['title'], n['sent_id'])
               for n in path_nodes if n['is_gold']}
    prec = len(covered) / len(path_nodes) if path_nodes else 0
    rec = len(covered) / len(gold) if gold else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
    tok = sum(len(n['text'].split()) for n in path_nodes)
    return prec, rec, f1, 1 - prec, tok, len(covered)

results = []
for sample in samples:
    nodes, edges, p_vecs, q_w, q_total, gold = build_graph(sample)
    if not edges:
        continue
    cands = []
    for u, v, etype in edges:
        if u == v:
            continue
        nu, nv = nodes[u], nodes[v]
        base = (nu['score'] + nv['score']) / 2
        union = nu['q_cov'] | nv['q_cov']
        ig_raw = sum(q_w[t] for t in union) / q_total
        cos = float(cosine_similarity(
            p_vecs[u:u+1], p_vecs[v:v+1])[0, 0])
        ig = ig_raw - LAMBDA * cos
        cands.append((base, ig, u, v))
    b = max(cands, key=lambda x: x[0])
    g = max(cands, key=lambda x: x[1])
    bp = [nodes[b[2]], nodes[b[3]]]
    gp = [nodes[g[2]], nodes[g[3]]]
    br = eval_path(bp, gold)
    gr = eval_path(gp, gold)

    key = red = 0
    for k in range(len(gp)):
        rem = [gp[j] for j in range(len(gp)) if j != k]
        cov_after = eval_path(rem, gold)[5]
        if cov_after < gr[5]:
            key += 1
        else:
            red += 1

    results.append({
        'base_prec': br[0], 'base_rec': br[1], 'base_f1': br[2],
        'base_red': br[3], 'base_tok': br[4],
        'ig_prec': gr[0], 'ig_rec': gr[1], 'ig_f1': gr[2],
        'ig_red': gr[3], 'ig_tok': gr[4],
        'ig_key': key, 'ig_red_node': red
    })

print("有效样本数:", len(results))
for k in ['base_prec', 'base_rec', 'base_f1', 'base_red',
          'ig_prec', 'ig_rec', 'ig_f1', 'ig_red']:
    print(k, round(np.mean([r[k] for r in results]), 4))
print("平均关键节点数:", round(np.mean([r['ig_key'] for r in results]), 2))
print("平均冗余节点数:", round(np.mean([r['ig_red_node'] for r in results]), 2))
