# -*- coding: utf-8 -*-
"""
酒店评论文本分析：词典匹配 + 描述性统计
复刻论文方法：数据清洗 -> 分词 -> 去停用词 -> 情感词典匹配 -> 描述性统计

数据：data/ChnSentiCorp_htl_all.csv (label, review)
词典：情感词典/
  - BosonNLP_sentiment_score.txt  带情感权重的词典（词 -> 分数，正=褒义 负=贬义）
  - NTUSD_positive_simplified.txt 台大正面词
  - NTUSD_negative_simplified.txt 台大负面词
  - praise.txt 清华褒义词
输出：仓库根目录下的 Excel
"""
import os, csv, io, re, math, statistics
from collections import Counter, defaultdict

# 路径基于本脚本所在位置，换电脑也能跑：脚本在 scripts/，数据与词典在上一级
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, 'data', 'ChnSentiCorp_htl_all.csv')
DICTDIR = os.path.join(BASE, '情感词典')
OUTDIR = BASE  # 结果 Excel 直接输出到仓库根目录
os.makedirs(OUTDIR, exist_ok=True)

import jieba

# ---------------- 1. 读取词典 ----------------
def read_any(path):
    raw = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'utf-16', 'utf-16le', 'gbk', 'utf-8'):
        try:
            return raw.decode(enc)
        except Exception:
            pass
    return raw.decode('utf-8', 'replace')

def load_boson(path):
    d = {}
    for line in read_any(path).splitlines():
        if '\t' in line:
            w, s = line.rsplit('\t', 1)
            w = w.strip()
            try:
                d[w] = float(s)
            except ValueError:
                pass
        elif ' ' in line:
            parts = line.rsplit(' ', 1)
            if len(parts) == 2:
                try:
                    d[parts[0].strip()] = float(parts[1])
                except ValueError:
                    pass
    return d

boson = load_boson(os.path.join(DICTDIR, 'BosonNLP_sentiment_score.txt'))
ntusd_pos = set(x.strip() for x in read_any(os.path.join(DICTDIR, 'NTUSD_positive_simplified.txt')).splitlines() if x.strip())
ntusd_neg = set(x.strip() for x in read_any(os.path.join(DICTDIR, 'NTUSD_negative_simplified.txt')).splitlines() if x.strip())
praise = set(x.strip() for x in read_any(os.path.join(DICTDIR, 'praise.txt')).splitlines() if x.strip())
pos_set = ntusd_pos | praise          # 正面词（两套合并）
neg_set = ntusd_neg                   # 负面词
print('DICT boson', len(boson), 'pos', len(pos_set), 'neg', len(neg_set), flush=True)

# ---------------- 2. 停用词 ----------------
stop = set(x.strip() for x in read_any(os.path.join(DICTDIR, 'stopwords_hit.txt')).splitlines() if x.strip())
extra_stop = set('的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 它 这 那 这个 那个 什么 怎么 因为 所以 但是 如果 虽然 可以 这样 那样 很 非常 太 也 还 又 再 在 有 被 把 让 给 对 从 到 为 以 之 其 且 并 则 于 啊 吧 呢 吗 哦 嗯 呀 啦 咯 哇 呀 这些 那些 一些 一点 一下 一直 就是 还是 只是 只有 已经 不是 就是 真的 实在 比较 特别 挺 蛮 嘛'.split())
stop |= extra_stop

# ---------------- 3. 文本清洗 + 分词 ----------------
def clean(text):
    text = re.sub(r'<[^>]+>', '', text)          # HTML标签
    text = re.sub(r'http\S+', '', text)          # 网址
    text = re.sub(r'[0-9]+', '', text)           # 数字
    text = re.sub(r'[\s　]+', '', text)          # 空白
    text = re.sub(r'[.。!！?？,，;；:：~～\-—_…·\'"“”‘’()（）\[\]【】{}《》/\\|+*#@&%$^<>=]', ' ', text)
    return text.strip()

def segment(text):
    words = jieba.lcut(clean(text), cut_all=False)
    return [w for w in words if len(w.strip()) > 0 and w not in stop and not w.isdigit()]

# ---------------- 4. 情感打分（词典匹配） ----------------
NEGATORS = {'不', '没', '无', '别', '非', '未', '否', '不是', '没有', '从不', '并不', '毫不'}
DEGREE = {'非常': 1.5, '很': 1.3, '特别': 1.5, '超': 1.4, '极': 1.6, '太': 1.3, '挺': 1.1, '比较': 0.8, '稍微': 0.7, '有点': 0.7}

def score_review(words):
    """返回 (boson总分, boson词数, 正面词数, 负面词数, 命中词明细)"""
    total = 0.0
    cnt = 0
    pos_n = 0
    neg_n = 0
    hits = []
    n = len(words)
    for i, w in enumerate(words):
        val = None
        kind = None
        # Boson 优先（带权重）
        if w in boson:
            val = boson[w]
            kind = 'boson'
        elif w in pos_set:
            val = 2.0
            kind = 'pos'
        elif w in neg_set:
            val = -2.0
            kind = 'neg'
        if val is None:
            continue
        # 程度副词放大（前一个词）
        mult = 1.0
        if i > 0 and words[i-1] in DEGREE:
            mult = DEGREE[words[i-1]]
        val = val * mult
        # 否定词反转（前1-2个词）
        negated = False
        for j in (i-1, i-2):
            if j >= 0 and words[j] in NEGATORS:
                negated = True
                break
        if negated:
            val = -val * 0.8
        total += val
        cnt += 1
        if val > 0:
            pos_n += 1
        elif val < 0:
            neg_n += 1
        hits.append((w, round(val, 2)))
    return total, cnt, pos_n, neg_n, hits

def classify(total, cnt, pos_n, neg_n):
    """综合判定情感：优先 Boson 归一化得分，回退到正负面词数量对比"""
    if cnt > 0:
        avg = total / cnt
        if avg > 0.3:
            return '正面', avg
        elif avg < -0.3:
            return '负面', avg
        else:
            # 中性区间用正负面词数量再判
            if pos_n > neg_n:
                return '正面', avg
            elif neg_n > pos_n:
                return '负面', avg
            return '中性', avg
    else:
        if pos_n > neg_n:
            return '正面', 0.0
        elif neg_n > pos_n:
            return '负面', 0.0
        return '中性', 0.0

# ---------------- 5. 主流程 ----------------
raw = open(DATA, 'rb').read().decode('utf-8-sig')
rows = list(csv.DictReader(io.StringIO(raw)))
print('ROWS', len(rows), flush=True)

results = []
all_pos_words = Counter()
all_neg_words = Counter()
all_words = Counter()
pos_hit = Counter()
neg_hit = Counter()

for idx, r in enumerate(rows):
    label = int(r['label'])           # 1=好评 0=差评（数据集自带，作为验证参照）
    review = r['review']
    words = segment(review)
    total, cnt, pos_n, neg_n, hits = score_review(words)
    emo, avg = classify(total, cnt, pos_n, neg_n)
    results.append({
        '序号': idx + 1,
        '数据集标签': '好评' if label == 1 else '差评',
        '情感判定': emo,
        '情感得分': round(avg, 3),
        '情感词总数': cnt,
        '正面词数': pos_n,
        '负面词数': neg_n,
        '分词数': len(words),
        '评论文本': review,
    })
    all_words.update(words)
    for w, v in hits:
        if v > 0:
            pos_hit[w] += 1
            all_pos_words[w] += 1
        else:
            neg_hit[w] += 1
            all_neg_words[w] += 1
    if (idx + 1) % 2000 == 0:
        print('  processed', idx + 1, flush=True)

# ---------------- 6. 描述性统计 ----------------
emo_dist = Counter(x['情感判定'] for x in results)
N = len(results)

# 与数据集标签一致性（把判定映射成 正面=好评, 负面=差评，中性单列）
agree = 0
eval_n = 0
confusion = Counter()
for x in results:
    truth = x['数据集标签']
    pred = x['情感判定']
    if pred == '中性':
        confusion[(truth, '中性')] += 1
        continue
    eval_n += 1
    pred_label = '好评' if pred == '正面' else '差评'
    confusion[(truth, pred_label)] += 1
    if pred_label == truth:
        agree += 1
accuracy = agree / eval_n if eval_n else 0

scores = [x['情感得分'] for x in results if x['情感词总数'] > 0]

def desc_stat(vals):
    vals = sorted(vals)
    n = len(vals)
    def q(p):
        return vals[min(n-1, int(p*n))]
    return {
        '样本数': n,
        '均值': round(statistics.mean(vals), 4),
        '中位数': round(statistics.median(vals), 4),
        '标准差': round(statistics.stdev(vals), 4) if n > 1 else 0,
        '最小值': round(vals[0], 4),
        '25分位': round(q(0.25), 4),
        '75分位': round(q(0.75), 4),
        '最大值': round(vals[-1], 4),
    }

score_stat_all = desc_stat(scores)
score_good = [x['情感得分'] for x in results if x['数据集标签']=='好评' and x['情感词总数']>0]
score_bad = [x['情感得分'] for x in results if x['数据集标签']=='差评' and x['情感词总数']>0]
stat_good = desc_stat(score_good)
stat_bad = desc_stat(score_bad)

print('EMO DIST', dict(emo_dist), flush=True)
print('ACCURACY', round(accuracy,4), 'eval_n', eval_n, flush=True)
print('SCORE STAT', score_stat_all, flush=True)

# ---------------- 7. 导出 Excel ----------------
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

wb = Workbook()
head_fill = PatternFill('solid', fgColor='4472C4')
head_font = Font(color='FFFFFF', bold=True)

def write_sheet(ws, headers, data, widths=None):
    ws.append(headers)
    for c in range(1, len(headers)+1):
        cell = ws.cell(row=1, column=c)
        cell.fill = head_fill
        cell.font = head_font
        cell.alignment = Alignment(horizontal='center', vertical='center')
    for row in data:
        ws.append(row)
    ws.freeze_panes = 'A2'
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

# Sheet1 逐条结果
ws1 = wb.active
ws1.title = '逐条情感分析'
write_sheet(
    ws1,
    ['序号','数据集标签','情感判定','情感得分','情感词总数','正面词数','负面词数','分词数','评论文本'],
    [[x['序号'],x['数据集标签'],x['情感判定'],x['情感得分'],x['情感词总数'],x['正面词数'],x['负面词数'],x['分词数'],x['评论文本']] for x in results],
    [8,12,12,12,12,10,10,10,80]
)

# Sheet2 整体统计
ws2 = wb.create_sheet('描述性统计')
lines = []
lines.append(['一、样本概况', ''])
lines.append(['评论总数', N])
lines.append(['好评数（数据集标签）', sum(1 for x in results if x['数据集标签']=='好评')])
lines.append(['差评数（数据集标签）', sum(1 for x in results if x['数据集标签']=='差评')])
lines.append(['', ''])
lines.append(['二、情感判定分布（词典匹配）', ''])
for k in ['正面','中性','负面']:
    lines.append([k, emo_dist.get(k,0), round(emo_dist.get(k,0)/N*100,2)])
lines.append(['', ''])
lines.append(['三、情感得分描述统计', ''])
for k, v in score_stat_all.items():
    lines.append([k, v])
lines.append(['', ''])
lines.append(['四、分组情感得分对比', ''])
lines.append(['指标', '好评组', '差评组'])
for k in ['样本数','均值','中位数','标准差','最小值','25分位','75分位','最大值']:
    lines.append([k, stat_good.get(k), stat_bad.get(k)])
lines.append(['', ''])
lines.append(['五、与数据集标签一致性验证', ''])
lines.append(['可评估条数（不含中性）', eval_n])
lines.append(['判定一致条数', agree])
lines.append(['准确率', round(accuracy,4)])
lines.append(['', ''])
lines.append(['六、混淆矩阵', '预测好评','预测差评','预测中性'])
lines.append(['实际好评', confusion[('好评','好评')], confusion[('好评','差评')], confusion[('好评','中性')]])
lines.append(['实际差评', confusion[('差评','好评')], confusion[('差评','差评')], confusion[('差评','中性')]])
write_sheet(ws2, ['统计项','数值/说明','占比%'], lines, [34,18,12])

# Sheet3 高频情感词
ws3 = wb.create_sheet('高频情感词')
TOP = 50
rows3 = []
for i, (w, c) in enumerate(pos_hit.most_common(TOP), 1):
    rows3.append(['正面', i, w, c, boson.get(w, '')])
for i, (w, c) in enumerate(neg_hit.most_common(TOP), 1):
    rows3.append(['负面', i, w, c, boson.get(w, '')])
write_sheet(ws3, ['情感极性','排名','词语','出现次数','Boson权重'], rows3, [12,8,18,12,14])

# Sheet4 高频词（全部，复刻论文TOP100）
ws4 = wb.create_sheet('高频词TOP100')
write_sheet(ws4, ['排名','词语','词频'], [[i,w,c] for i,(w,c) in enumerate(all_words.most_common(100),1)], [8,20,12])

# Sheet5 方法说明
ws5 = wb.create_sheet('方法说明')
notes = [
 ['文本分析方法说明（词典匹配 + 描述性统计）', ''],
 ['', ''],
 ['数据来源', 'ChnSentiCorp_htl_all.csv（酒店评论基准数据集，7766条，自带好评/差评标签）'],
 ['', ''],
 ['分析步骤', ''],
 ['1. 数据清洗', '去HTML标签、网址、数字、空白与标点'],
 ['2. 中文分词', 'jieba 精确模式'],
 ['3. 去停用词', '哈工大停用词表(769词) + 补充常用虚词'],
 ['4. 情感词典匹配', 'BosonNLP带权词典(11.4万词)为主，台大NTUSD简体和清华褒贬词典为辅'],
 ['5. 打分规则', '情感得分=命中词的平均权重；程度副词放大，否定词反转；综合正负面词数判定情感'],
 ['6. 描述性统计', '情感分布、得分均值/中位数/标准差/分位数、分组对比、与标签一致性'],
 ['', ''],
 ['词典来源', ''],
 ['BosonNLP', 'https://github.com/Shimon-Guo/chinese_sentiment_dictionary (BosonNLP_sentiment_score.txt)'],
 ['NTUSD简体', 'https://github.com/ntunlplab/NTUSD'],
 ['清华褒贬词典', 'https://github.com/Shimon-Guo/chinese_sentiment_dictionary'],
 ['', ''],
 ['重要说明', '情感判定与数据集标签的一致性验证在“描述性统计”表中；中性评论不纳入准确率计算'],
 ['复刻提示', '报告需注明：方法参照ROST词频+情感分析思路，改用Python词典匹配实现；数据改用公开基准数据集'],
]
write_sheet(ws5, ['项目','说明'], notes, [24,95])

xlsx_path = os.path.join(OUTDIR, '酒店评论文本分析结果.xlsx')
wb.save(xlsx_path)
print('SAVED', xlsx_path, flush=True)

# 保存中间数据供绘图
import json
summary = {
    'emo_dist': {k: emo_dist.get(k,0) for k in ['正面','中性','负面']},
    'accuracy': round(accuracy,4),
    'eval_n': eval_n,
    'score_stat_all': score_stat_all,
    'stat_good': stat_good,
    'stat_bad': stat_bad,
    'top_pos': pos_hit.most_common(20),
    'top_neg': neg_hit.most_common(20),
    'top_all': all_words.most_common(60),
    'N': N,
}
with open(os.path.join(OUTDIR, '_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('DONE', flush=True)
