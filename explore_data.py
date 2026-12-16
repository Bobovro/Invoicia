"""Genera estadísticas y gráficos exploratorios locales: python explore_data.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from credito.datos import MORA, NUMERICAS, ROOT, TARGET, cargar_datos, perfil_calidad


def explorar(carpeta=ROOT, salida=ROOT/'outputs/exploracion'):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    train, test = cargar_datos(carpeta)
    calidad = perfil_calidad(train,test)
    (salida/'calidad_datos.json').write_text(json.dumps(calidad,ensure_ascii=False,indent=2),encoding='utf-8')
    campos = [*NUMERICAS,'DISBURSED_AMOUNT','ASSET_COST','PRI_NO_OF_ACCTS','PRI_OVERDUE_ACCTS','NO_OF_INQUIRIES']
    train[campos].describe(percentiles=[.25,.5,.75,.99]).T.to_csv(salida/'estadisticas.csv',encoding='utf-8-sig')
    train.groupby('MES')[TARGET].agg(creditos='size',incumplimientos='sum',tasa='mean').to_csv(salida/'tasas_mensuales.csv',encoding='utf-8-sig')
    train.loc[train.PERFORM_CNS_SCORE.eq(0),'PERFORM_CNS_SCORE_DESCRIPTION'].value_counts().to_csv(salida/'puntaje_cero.csv',encoding='utf-8-sig')
    def guardar(fig,nombre):
        fig.update_layout(template='plotly_white',font={'family':'Segoe UI, Arial'},height=540)
        fig.write_html(salida/f'{nombre}.html',include_plotlyjs='directory',full_html=True)
    conteos,bordes = np.histogram(train.LTV,bins=28)
    guardar(go.Figure(go.Bar(x=(bordes[:-1]+bordes[1:])/2,y=conteos,width=np.diff(bordes))).update_layout(title='Distribución del LTV · train completo',xaxis_title='LTV (%)',yaxis_title='Créditos'),'01_histograma_ltv')
    limite = train.DISBURSED_AMOUNT.quantile(.99)
    monto = train.loc[train.DISBURSED_AMOUNT.le(limite),'DISBURSED_AMOUNT']
    conteos,bordes = np.histogram(monto,bins=28)
    guardar(go.Figure(go.Bar(x=(bordes[:-1]+bordes[1:])/2,y=conteos,width=np.diff(bordes))).update_layout(title=f'Monto desembolsado hasta P99 ({limite:,.0f}) · recorte solo visual',xaxis_title='Monto (unidad monetaria original)',yaxis_title='Créditos'),'02_histograma_monto')
    cajas = go.Figure()
    for valor,nombre in [(0,'Pagó a tiempo'),(1,'Incumplió')]:
        valores = train.loc[train[TARGET].eq(valor),'LTV']
        q1,mediana,q3 = valores.quantile([.25,.5,.75])
        iqr = q3-q1
        cajas.add_trace(go.Box(name=nombre,q1=[q1],median=[mediana],q3=[q3],lowerfence=[valores.loc[valores.ge(q1-1.5*iqr)].min()],upperfence=[valores.loc[valores.le(q3+1.5*iqr)].max()],boxpoints=False))
    guardar(cajas.update_layout(title='LTV por resultado · estadísticas del train completo; extremos ocultos',yaxis_title='LTV (%)'),'03_cajas_ltv')
    con_score = train.loc[train.PERFORM_CNS_SCORE.gt(0)]
    muestra = pd.concat([grupo.sample(min(5000,len(grupo)),random_state=42) for _,grupo in con_score.groupby(TARGET)])
    muestra = muestra.assign(resultado=muestra[TARGET].map({0:'Pagó a tiempo',1:'Incumplió'}))
    guardar(px.violin(muestra,x='resultado',y='PERFORM_CNS_SCORE',box=True,points=False,title='Puntajes mayores que cero · muestra de hasta 5.000 por resultado',labels={'resultado':'Resultado de primera cuota','PERFORM_CNS_SCORE':'Puntaje de buró'}),'04_violin_puntaje')
    limites = train[['DISBURSED_AMOUNT','ASSET_COST']].quantile(.99)
    central = train.loc[train[['DISBURSED_AMOUNT','ASSET_COST']].le(limites).all(axis=1)]
    muestra = central.sample(min(4000,len(central)),random_state=42)
    guardar(px.scatter(muestra,x='ASSET_COST',y='DISBURSED_AMOUNT',opacity=.3,title='Costo y desembolso · muestra reproducible de hasta 4.000, hasta P99 de ambos',labels={'ASSET_COST':'Costo del vehículo (unidad original)','DISBURSED_AMOUNT':'Desembolso (unidad original)'}),'05_dispersion_montos')
    grupo = train[MORA].gt(0).map({True:'Una o más cuentas',False:'Ninguna cuenta'})
    tabla = train.groupby(grupo)[TARGET].agg(n='size',tasa='mean').reset_index()
    tabla.to_csv(salida/'tasas_mora.csv',index=False,encoding='utf-8-sig')
    guardar(go.Figure(go.Bar(x=tabla.tasa,y=tabla.iloc[:,0],orientation='h',text=[f'{t:.1%} · n={n:,}' for t,n in zip(tabla.tasa,tabla.n)],textposition='auto')).update_layout(title='Incumplimiento de la primera cuota según mora previa',xaxis={'title':'Tasa de incumplimiento','tickformat':'.0%'}),'06_mora_previa')
    print(f'Estadísticas y seis gráficos guardados en {salida}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/exploracion')
    args = parser.parse_args()
    explorar(args.data_dir,args.output_dir)
