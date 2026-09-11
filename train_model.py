from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

DATA=Path('/mnt/data/merged_flood_rainfall_training_dataset.csv')
OUT=Path('/mnt/data/weather_site/model')
OUT.mkdir(exist_ok=True)
CLASSES=['Clear','Cloudy','Light Rain','Moderate Rain','Heavy Rain','Thunderstorm']
USER=['latitude','longitude','hour','month','is_monsoon_season','elevation_m','slope_degree','distance_to_river_km','distance_to_coast_km','drainage_density_km_per_km2','population_density_per_km2','sat_brightness_temp_k','cloud_top_height_km','cloud_top_temp_c','satellite_rainfall_estimate_mm','radar_reflectivity_dbz','doppler_radial_velocity_ms','cape_jkg','temperature_c','dew_point_c','humidity_pct','mslp_hpa','wind_speed_kmph','wind_direction_deg','soil_moisture_pct','antecedent_rainfall_24hr_mm','antecedent_rainfall_72hr_mm','antecedent_rainfall_7day_mm','ground_station_rainfall_mm_24hr','nwp_forecast_precip_mm','river_water_level_m','rainfall_mm_next3hr','city','season','terrain_type','land_use_type','data_source','temporal_resolution']
NUM=[x for x in USER if x not in ['city','season','terrain_type','land_use_type','data_source','temporal_resolution']]
CAT=['city','season','terrain_type','land_use_type','data_source','temporal_resolution']

def engineer(df):
    out=df.copy()
    for c in ['hour','month','wind_direction_deg','ground_station_rainfall_mm_24hr','satellite_rainfall_estimate_mm','nwp_forecast_precip_mm','antecedent_rainfall_24hr_mm','radar_reflectivity_dbz','cape_jkg','humidity_pct','cloud_top_height_km','wind_speed_kmph','is_monsoon_season']:
        out[c]=pd.to_numeric(out[c],errors='coerce')
    hour=out.hour.fillna(12); month=out.month.fillna(6); wdir=out.wind_direction_deg.fillna(0)
    out['hour_sin']=np.sin(2*np.pi*hour/24); out['hour_cos']=np.cos(2*np.pi*hour/24)
    out['month_sin']=np.sin(2*np.pi*month/12); out['month_cos']=np.cos(2*np.pi*month/12)
    out['wind_dir_sin']=np.sin(2*np.pi*wdir/360); out['wind_dir_cos']=np.cos(2*np.pi*wdir/360)
    rain_cols=[c for c in ['ground_station_rainfall_mm_24hr','satellite_rainfall_estimate_mm','antecedent_rainfall_24hr_mm','nwp_forecast_precip_mm'] if c in out]
    rain=out[rain_cols].max(axis=1,skipna=True).fillna(0).combine(out.rainfall_mm_next3hr.fillna(0)*4, max)
    out['rain_proxy_mm']=rain
    return out

def labels(df):
    rain=df.rain_proxy_mm.fillna(0); radar=df.radar_reflectivity_dbz.fillna(0); cape=df.cape_jkg.fillna(0); hum=df.humidity_pct.fillna(0); ch=df.cloud_top_height_km.fillna(0); wind=df.wind_speed_kmph.fillna(0); next3=df.rainfall_mm_next3hr.fillna(0); tb=df.sat_brightness_temp_k if 'sat_brightness_temp_k' in df else pd.Series(np.nan,index=df.index)
    thunder=((cape>=1000)&((radar>=30)|(rain>=10)|(next3>=5)))|((radar>=45)&(cape>=700))|((rain>=20)&(cape>=800)&(wind>=25))
    heavy=(rain>=64.5)|(radar>=45)|(next3>=15); moderate=(rain>=15.6)|(radar>=30)|(next3>=5); light=(rain>=2.5)|(radar>=18)|(next3>=.5); cloudy=(hum>=70)|(ch>=6)|(tb<250)
    y=np.full(len(df),'Clear',object); y[cloudy.to_numpy()]='Cloudy'; y[light.to_numpy()]='Light Rain'; y[moderate.to_numpy()]='Moderate Rain'; y[heavy.to_numpy()]='Heavy Rain'; y[thunder.to_numpy()]='Thunderstorm'; return pd.Series(y,index=df.index)

df=pd.read_csv(DATA,low_memory=False)
df=engineer(df); y=labels(df)
# Use user-enterable fields + engineered cyclical fields + rain proxy. This keeps inference fast.
features=USER+['hour_sin','hour_cos','month_sin','month_cos','wind_dir_sin','wind_dir_cos','rain_proxy_mm']
X=df[features].copy()
for c in CAT: X[c]=X[c].astype('string').fillna('Unknown').replace('','Unknown')
for c in NUM+[x for x in features if x not in USER and x not in CAT]: X[c]=pd.to_numeric(X[c],errors='coerce')
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median'))]),[c for c in features if c not in CAT]),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore',sparse_output=True))]),CAT)],remainder='drop')
Xp=pre.fit_transform(Xtr); Xv=pre.transform(Xte)
print('matrix',Xp.shape)
rf=RandomForestClassifier(n_estimators=160,max_depth=16,min_samples_leaf=3,max_features='sqrt',n_jobs=-1,random_state=42,class_weight='balanced_subsample')
rf.fit(Xp,ytr)
classes=np.array(CLASSES); mp={c:i for i,c in enumerate(CLASSES)}; yid=ytr.map(mp); counts=ytr.value_counts().reindex(CLASSES).fillna(0); inv=(len(ytr)/(len(CLASSES)*counts.replace(0,np.nan))).fillna(1); sw=ytr.map(inv.to_dict()).astype(float)
xgb=XGBClassifier(n_estimators=220,max_depth=7,learning_rate=.08,subsample=.82,colsample_bytree=.82,min_child_weight=3,reg_lambda=1.2,objective='multi:softprob',num_class=6,eval_metric='mlogloss',tree_method='hist',n_jobs=-1,random_state=42)
xgb.fit(Xp,yid,sample_weight=sw)
joblib.dump({'preprocessor':pre,'random_forest':rf,'xgboost':xgb,'classes':CLASSES,'rf_weight':.45,'xgb_weight':.55,'feature_cols':features,'numeric_cols':[c for c in features if c not in CAT],'categorical_cols':CAT},OUT/'weather_ensemble.joblib',compress=3)
(OUT/'feature_schema.json').write_text(json.dumps({'features':USER,'all_model_features':features,'classes':CLASSES},indent=2))
print('saved')
