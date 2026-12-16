# -*- coding: utf-8 -*-
"""根据分析结果生成可视化图表"""
import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = BASE
# 自动查找中文字体：优先仓库内，其次系统常见字体
candidates = [
    os.path.join(BASE, 'fonts', 'LXGWWenKaiLite-Regular.ttf'),
    r'C:\Windows\Fonts\msyh.ttc',
    r'C:\Windows\Fonts\simhei.ttf',
    '/System/Library/Fonts/PingFang.ttc',
]
FONT = next((f for f in candidates if os.path.exists(f)), None)
if FONT:
    font_manager.fontManager.addfont(FONT)
    plt.rcParams['font.sans-serif'] = [font_manager.FontProperties(fname=FONT).get_name()]
else:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

with open(os.path.join(OUTDIR, '_summary.json'), encoding='utf-8') as f:
    s = json.load(f)

# 中国股市/情感配色：正面红、负面绿（符合国内习惯）；中性灰
C_POS, C_NEG, C_NEU = '#D64545', '#3AA76D', '#9AA0A6'

# 图1 情感分布饼图
emo = s['emo_dist']
labels = ['正面', '中性', '负面']
vals = [emo['正面'], emo['中性'], emo['负面']]
colors = [C_POS, C_NEU, C_NEG]
fig, ax = plt.subplots(figsize=(7, 5.4), dpi=150)
wedges, texts, autotexts = ax.pie(
    vals, labels=labels, colors=colors, autopct='%1.1f%%',
    startangle=90, textprops={'fontsize': 13},
    wedgeprops={'edgecolor': 'white', 'linewidth': 2}
)
for t in autotexts:
    t.set_color('white'); t.set_fontsize(12); t.set_fontweight('bold')
ax.set_title('酒店评论情感判定分布（词典匹配法）', fontsize=16, fontweight='bold', pad=15)
ax.text(0, -1.35, f"共 {s['N']} 条评论　|　与数据集标签一致率 {s['accuracy']*100:.1f}%",
        ha='center', fontsize=11, color='#555')
plt.tight_layout()
p1 = os.path.join(OUTDIR, '图1_情感分布.png')
plt.savefig(p1, bbox_inches='tight'); plt.close()
print('saved', p1)

# 图2 情感得分分组柱状对比
good, bad = s['stat_good'], s['stat_bad']
metrics = ['均值', '中位数', '25分位', '75分位']
gvals = [good[m] for m in metrics]
bvals = [bad[m] for m in metrics]
import numpy as np
x = np.arange(len(metrics)); w = 0.36
fig, ax = plt.subplots(figsize=(8, 5.4), dpi=150)
b1 = ax.bar(x - w/2, gvals, w, label='好评组', color=C_POS)
b2 = ax.bar(x + w/2, bvals, w, label='差评组', color=C_NEG)
ax.axhline(0, color='#888', lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylabel('情感得分', fontsize=12)
ax.set_title('好评组 vs 差评组 情感得分对比', fontsize=16, fontweight='bold', pad=15)
ax.legend(fontsize=12)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}', xy=(bar.get_x()+bar.get_width()/2, h),
                    xytext=(0, 4 if h>=0 else -14), textcoords='offset points',
                    ha='center', fontsize=9)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
p2 = os.path.join(OUTDIR, '图2_情感得分对比.png')
plt.savefig(p2, bbox_inches='tight'); plt.close()
print('saved', p2)

# 图3 高频正面词 / 负面词 横向条形
top_pos = s['top_pos'][:12]
top_neg = s['top_neg'][:12]
fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=150)
for ax, data, title, color in [
    (axes[0], top_pos, '高频正面词 TOP12', C_POS),
    (axes[1], top_neg, '高频负面词 TOP12', C_NEG),
]:
    words = [w for w, c in data][::-1]
    cnts = [c for w, c in data][::-1]
    ax.barh(words, cnts, color=color)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.tick_params(axis='y', labelsize=11)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
fig.suptitle('高频情感词对比（词典匹配命中次数）', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
p3 = os.path.join(OUTDIR, '图3_高频情感词.png')
plt.savefig(p3, bbox_inches='tight'); plt.close()
print('saved', p3)

# 图4 全部高频词词云
from wordcloud import WordCloud
freq = {w: c for w, c in s['top_all']}
wc = WordCloud(
    font_path=FONT, width=1000, height=600, background_color='white',
    max_words=120, colormap='viridis', contour_width=0,
    random_state=42
).generate_from_frequencies(freq)
p4 = os.path.join(OUTDIR, '图4_高频词词云.png')
wc.to_file(p4)
print('saved', p4)
print('ALL CHARTS DONE')
