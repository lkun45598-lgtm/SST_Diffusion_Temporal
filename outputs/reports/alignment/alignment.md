# 三源对齐报告（check_alignment.py）

- MUR: shape (701, 951)  海/有效占比 47.9%  范围 1.08~28.28 °C  均值 22.46
- JAXA: shape (701, 951)  海/有效占比 22.5%  范围 17.80~32.66 °C  均值 28.60
- LLC: shape (701, 951)  海/有效占比 46.1%  范围 23.50~31.08 °C  均值 28.90
- MUR 与 LLC 海洋掩码一致率: 98.17%  (LLC 独有海 59 点, MUR 独有海 12134 点)
- JAXA 有效点中落在 MUR 陆地的比例: 0.001%
- 纬向平均：北缘(行0-20) 11.88 °C, 南缘(行-20:) 25.58 °C  (北向上，应为北冷南暖)
- PSD JAXA L3C: 无完整无 NaN 块，跳过
- PSD 图: outputs/reports/alignment/psd.png
- quicklook: outputs/reports/alignment/quicklook.png