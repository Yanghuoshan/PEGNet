import matplotlib.pyplot as plt
import numpy as np

# 示例：基础雷达图结构
labels=np.array(['Metric1', 'Metric2', 'Metric3', 'Metric4'])
stats=np.array([0.8, 0.6, 0.7, 0.9])

angles=np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
stats=np.concatenate((stats,[stats[0]]))
angles += angles[:1]

fig, ax = plt.subplots(figsize=(6,6), subplot_kw=dict(polar=True))
ax.plot(angles, stats, 'o-', linewidth=2)
ax.fill(angles, stats, alpha=0.25)
ax.set_thetagrids(np.degrees(angles[:-1]), labels)
plt.savefig('test.png')
