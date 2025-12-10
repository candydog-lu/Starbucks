import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats

# 1. 专业化设置
plt.rcParams['font.family'] = ['Arial', 'SimHei', 'DejaVu Sans']  # 支持中文
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
print("=" * 60)
print("星巴克马来西亚顾客数据分析表")
print("=" * 60)

# 2. 数据加载与概览
df = pd.read_csv(r"E:\Starbucks\Starbucks satisfactory survey encode cleaned.csv")

print("\n 数据概览:")
print(f"数据集规模: {df.shape[0]} 行, {df.shape[1]} 列")
print(f"数据字段示例: {df.columns.tolist()[:8]}...")

# 3. 业务标签映射
age_map = {0: '0-20y', 1: '20-29y', 2: '30-39y', 3: 'over 40y'}
income_map = {0: '<25k MYR', 1: '25-50k MYR', 2: '50-100k MYR', 3: '100-150k MYR', 4: '>150k MYR'}
gender_map = {0: 'female', 1: 'male'}
promo_map = {0: '通过App获取促销', 1: '未通过App获取促销'}  # 促销渠道映射

# 应用映射创建新列
df['age_group'] = df['age'].map(age_map)
df['income_group'] = df['income'].map(income_map)
df['gender_group'] = df['gender'].map(gender_map)
df['promo_group'] = df['promoMethodApp'].map(promo_map)  # 促销渠道分组列

# 产品相关列定义（用于报告部分）
product_cols = ['itemPurchaseCoffee', 'itempurchaseCold', 'itemPurchasePastries',
                'itemPurchaseJuices', 'itemPurchaseSandwiches', 'itemPurchaseOthers']
product_names = ['Coffee', 'Cold Drinks', 'Pastries', 'Fruit Juice', 'Sandwiches', 'Others']


# 4. 核心可视化（四合一图表）
print("\n 生成核心洞察图表...")
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
fig.suptitle('Core Insights on Starbucks Malaysia Customers', fontsize=12, fontweight='bold', y=0.98, x=0.4)

# 图表1: 年龄-收入分布热力图
age_income_crosstab = pd.crosstab(df['age_group'], df['income_group'], normalize='index') * 100
sns.heatmap(age_income_crosstab, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[0, 0], cbar_kws={'label': 'percentage(%)'})
axes[0, 0].set_title('1. Age-Income Distribution Heatmap', fontweight='bold', pad=15, fontsize=8, loc='left')
axes[0, 0].set_xlabel('Annual Income Groups', loc='left', fontsize=6)
axes[0, 0].set_ylabel('Age Groups', labelpad=10, fontsize=10)
axes[0, 0].tick_params(axis='x', labelsize=7)
axes[0, 0].tick_params(axis='y', labelsize=10)


# 图表2: 价格满意度与App促销渠道关系（分组柱状图）
# 计算交叉表（按促销渠道分组的价格满意度占比）
cross_table = pd.crosstab(
    df['promo_group'],  # 行：促销渠道分组
    df['priceRate'],    # 列：价格满意度（原数据集中的价格评分字段，根据实际字段名调整）
    normalize='index'
).round(3) * 100

# 绘制分组柱状图
cross_table.T.plot(kind='bar', width=0.6, color=['#3498db', '#e74c3c'], ax=axes[0, 1])

# 图表样式设置
axes[0, 1].set_title('2. Price Satisfaction by App Promotion Channel',
                     fontweight='bold', fontsize=10, pad=15)
axes[0, 1].set_xlabel('Price Satisfaction Score', fontsize=9,x=0)
axes[0, 1].set_ylabel('User Proportion (%)', fontsize=9)
axes[0, 1].set_xticklabels(cross_table.columns, rotation=0, fontsize=8)
axes[0, 1].legend(title='Promotion Channel', fontsize=8, title_fontsize=9)
axes[0, 1].grid(axis='y', alpha=0.3)
axes[0, 1].tick_params(axis='y', labelsize=8)


# 图表3: 客户满意度多维度雷达图
rating_cols = [col for col in df.columns if 'Rate' in col and col != 'chooseRate']
rating_labels = [col.replace('Rate', '') for col in rating_cols]
rating_means = [df[col].mean() for col in rating_cols]

angles = np.linspace(0, 2 * np.pi, len(rating_labels), endpoint=False).tolist()
rating_means += rating_means[:1]  # 闭合雷达图
angles += angles[:1]

# 使用子图3的极坐标
axes[1, 0] = plt.subplot(2, 2, 3, polar=True)
axes[1, 0].plot(angles, rating_means, 'o-', linewidth=2, color='darkorange')
axes[1, 0].fill(angles, rating_means, color='darkorange', alpha=0.25)
axes[1, 0].set_thetagrids(np.degrees(angles[:-1]), rating_labels)
axes[1, 0].set_title('3. Multi-dimensional Satisfaction Radar Chart', fontweight='bold', fontsize=8)
axes[1, 0].set_ylim(0, max(rating_means) + 1)
axes[1, 0].grid(True)


# 图表4: 消费行为与忠诚度关联散点图
axes[1, 1].scatter(df['visitNo'], df['spendPurchase'], c=df['loyal'], cmap='coolwarm', alpha=0.7, s=50)
axes[1, 1].set_xlabel('Number of Store Visits', fontsize=9)
axes[1, 1].set_ylabel('Consumption Amount (MYR)', fontsize=9)  
axes[1, 1].set_title('4. Consumption vs Loyalty (Warmer = More Loyal)', fontweight='bold', fontsize=8)
# 添加趋势线
z = np.polyfit(df['visitNo'], df['spendPurchase'], 1)
p = np.poly1d(z)
axes[1, 1].plot(df['visitNo'], p(df['visitNo']), "r--", alpha=0.8, label='Trend Line')
axes[1, 1].legend(fontsize=8)
axes[1, 1].tick_params(labelsize=8)


# 调整布局并保存
plt.tight_layout(rect=[0, 0, 1, 0.96])  # 预留suptitle空间
plt.savefig('Starbucks_Customer_Insights.png', dpi=300, bbox_inches='tight')
print("核心图表已保存为 'Starbucks_Customer_Insights.png'")
plt.show()


# 5. 数据分析报告与洞察（新增价格满意度与促销渠道分析）
print("\n" + "=" * 60)
print("关键数据分析报告")
print("=" * 60)

# 5.1 客户基本画像
print(f"\n1. 客户基本画像:")
print(f"   • 主力年龄层: {df['age_group'].mode().values[0]} (占比 {df['age_group'].value_counts(normalize=True).iloc[0]*100:.1f}%)")
print(f"   • 主要收入区间: {df['income_group'].mode().values[0]}")
print(f"   • 性别比例: 男性 {df['gender'].mean()*100:.1f}%, 女性 {(1-df['gender'].mean())*100:.1f}%")

# 5.2 价格满意度与促销渠道关系分析（新增）
print(f"\n2. 价格满意度与促销渠道关系:")
# 计算高满意度（4-5分）占比
high_satisfaction = cross_table[[4, 5]].sum(axis=1)  # 假设4-5分为高满意度
for channel, rate in high_satisfaction.items():
    print(f"   • {channel}的高价格满意度占比: {rate:.1f}%")
# 统计检验（卡方检验）
chi2, p_value, dof, expected = stats.chi2_contingency(pd.crosstab(df['promoMethodApp'], df['priceRate']))
print(f"   • 相关性检验: 卡方值={chi2:.2f}, P值={p_value:.4f}")
if p_value < 0.05:
    print(f"   • 结论: 促销渠道与价格满意度存在显著关联（95%置信水平）")
else:
    print(f"   • 结论: 促销渠道与价格满意度无显著关联")

# 5.3 客户忠诚度分析
loyal_rate = df['loyal'].mean() * 100
print(f"\n3. 客户忠诚度分析:")
print(f"   • 整体忠诚客户占比: {loyal_rate:.1f}%")
print(f"   • 忠诚客户与非忠诚客户数量比: {int(df['loyal'].sum())}:{int((df['loyal']==0).sum())}")

# 5.4 收入对忠诚度的统计检验
print(f"\n4. 收入对忠诚度的影响检验:")
income_loyalty_table = pd.crosstab(df['income'], df['loyal'])
chi2, p_value, dof, expected = stats.chi2_contingency(income_loyalty_table)
print(f"   • 卡方检验结果: 卡方值 = {chi2:.3f}, P值 = {p_value:.4f}")
if p_value < 0.05:
    print(f"   • 结论: 在95%置信水平下，收入水平对客户忠诚度有显著影响。")
    loyalty_by_income = df.groupby('income_group')['loyal'].mean().sort_values(ascending=False)
    top_group = loyalty_by_income.index[0]
    print(f"   • 行动建议: 重点关注并维护「{top_group}」客户群，其忠诚度最高({loyalty_by_income.iloc[0]*100:.1f}%)。")
else:
    print(f"   • 结论: 在本样本中，收入水平对客户忠诚度无显著统计影响。")
    print(f"   • 行动建议: 忠诚度驱动因素可能在于产品、服务或体验，建议进行更深度的用户访谈。")

# 5.5 产品策略建议
print(f"\n5. 产品策略建议:")
for col, name in zip(product_cols, product_names):
    purchase_rate = (df[col] > 0).mean() * 100
    if purchase_rate > 30:
        print(f"   • 核心产品「{name}」: 购买率高达 {purchase_rate:.1f}%，应作为引流与创新的重点。")
    elif purchase_rate < 10:
        print(f"   • 潜力产品「{name}」: 购买率仅 {purchase_rate:.1f}%，可考虑与核心产品捆绑促销或优化。")

# 5.6 综合运营建议（新增促销渠道相关建议）
print(f"\n6. 综合运营建议:")
print(f"   • 促销策略: 若App渠道能提升价格满意度，可加大App专属优惠投放，覆盖{df[df['promoMethodApp']==0].shape[0]}名现有用户")
print(f"   • 精准营销: 针对{df['age_group'].mode().values[0]}主力客群，在社交媒体推送「年轻化」内容。")
print(f"   • 体验优化: 根据雷达图，持续提升评分最低的「{rating_labels[np.argmin(rating_means)]}」维度。")
print(f"   • 忠诚计划: 设计激励策略，重点转化占比{100-loyal_rate:.1f}%的非忠诚客户。")

print("\n" + "=" * 60)
print("报告生成完毕。")
print("=" * 60)