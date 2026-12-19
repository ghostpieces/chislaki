from stats_lab import df,cols,r,out
import plotly.graph_objects as go
counts=df.species.value_counts()
bar=go.Figure(go.Bar(x=counts.index,y=counts.values,text=[f'{v} ({v/len(df):.1%})' for v in counts],textposition='auto'))
bar.update_layout(xaxis_title='Вид',yaxis_title='Число растений')
heat=go.Figure(go.Heatmap(z=r.values,x=cols,y=cols,zmin=-1,zmax=1,colorscale='RdBu',texttemplate='%{z:.2f}'))
heat.update_yaxes(autorange='reversed')
for i,graph in [(3,bar),(6,heat)]:
    graph.write_html(out/f'{i}_plotly.html',include_plotlyjs=True)
