"""Independent AI-assisted survey analytics demo; all responses simulated."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from matplotlib import pyplot as plt
from pathlib import Path
rng=np.random.default_rng(42)
n=2000
wave=np.repeat(np.arange(1,5),n)
delivery=rng.binomial(1, .83-(wave-1)*.045)
quality=rng.integers(1,6,len(wave))
value=rng.integers(1,6,len(wave))
p=1/(1+np.exp(-(-2.5+1.3*delivery+.48*quality+.35*value-.07*(wave-1))))
y=rng.binomial(1,p)
df=pd.DataFrame({'response_id':np.arange(1,len(y)+1),'wave':wave,'on_time_delivery':delivery,'quality_rating':quality,'value_rating':value,'satisfied':y})
assert df.response_id.is_unique and not df.isna().any().any()
summary=df.groupby('wave').satisfied.agg(['size','mean','sum'])
z=norm.ppf(.975); N=summary['size']; ph=summary['mean']; den=1+z*z/N
center=(ph+z*z/(2*N))/den; half=z*np.sqrt(ph*(1-ph)/N+z*z/(4*N*N))/den
summary['low']=center-half;summary['high']=center+half
p1,p4=ph.iloc[[0,3]]; pooled=(summary['sum'].iloc[0]+summary['sum'].iloc[3])/(2*n)
pval=2*norm.sf(abs((p4-p1)/np.sqrt(pooled*(1-pooled)*2/n)))
features=['on_time_delivery','quality_rating','value_rating']; train=df.wave<4; test=~train
model=LogisticRegression(max_iter=1000).fit(df.loc[train,features],df.loc[train,'satisfied'])
pred=model.predict_proba(df.loc[test,features])[:,1]
auc=roc_auc_score(df.loc[test,'satisfied'],pred)
print(summary.to_string()); print('p-value',pval,'AUC',auc,'Brier',brier_score_loss(df.loc[test,'satisfied'],pred))
phrases={
 'positive': [('The delivery was prompt and the product was excellent','Prompt delivery and excellent quality'),('Good value and helpful service','Helpful service and good value'),('Very satisfied with the quality and fast delivery','Fast delivery and satisfying quality'),('Excellent service, good quality and fair price','Good service and fair price')],
 'negative': [('The delivery was late and the product was disappointing','Late delivery and disappointing quality'),('Poor value and unhelpful service','Unhelpful service and poor value'),('Very dissatisfied with the quality and slow delivery','Slow delivery and poor quality'),('Terrible service, poor quality and high price','Poor service and high price')],
 'neutral': [('The product arrived and I used it once','I used the product once'),('The order was received yesterday','I received the order yesterday'),('I purchased the standard version','I bought the standard version'),('The package contained the item ordered','The item was in the package')]
}
labels=np.where(rng.random(len(df))<.17,'neutral',np.where(df.satisfied.eq(1),'positive','negative'))
texts=[phrases[label][rng.integers(0,4)][int(w==4)] for label,w in zip(labels,df.wave)]
df['feedback']=texts; df['synthetic_sentiment_label']=labels
nlp=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=1000))
nlp.fit(df.loc[train,'feedback'],df.loc[train,'synthetic_sentiment_label'])
df['predicted_sentiment']=nlp.predict(df.feedback)
ct=pd.crosstab(df.wave,df.predicted_sentiment,normalize='index').mul(100)
print(ct.round(1))
if __name__=='__main__':
    out=Path(__file__).resolve().parent
    df.to_csv(out/'synthetic_consumer_survey.csv',index=False)
    summary.to_csv(out/'wave_summary.csv')
    ct.to_csv(out/'sentiment_by_wave.csv')
    (out/'text_validation.txt').write_text(classification_report(df.loc[test,'synthetic_sentiment_label'],df.loc[test,'predicted_sentiment'])+'\nTemplate-generated labels; no real-world validation.\n')
    fig,ax=plt.subplots(figsize=(7,3.4)); ax.errorbar(summary.index,summary['mean']*100,yerr=[(summary['mean']-summary.low)*100,(summary.high-summary['mean'])*100],marker='o',capsize=4);ax.set(xticks=[1,2,3,4],xlabel='Survey wave',ylabel='Satisfied (%)',title='Simulated consumer satisfaction');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'satisfaction_trend.png',dpi=150);plt.close(fig)
    (out/'dashboard.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Survey results</title><h1>Simulated survey results</h1><p>AI-assisted independent demonstration; no real survey data.</p><p>Held-out ROC-AUC '+f'{auc:.3f}'+'</p><img src="satisfaction_trend.png" alt="Satisfaction trend">'+ct.round(1).to_html()+'</html>')
