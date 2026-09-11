from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from flask import Flask, jsonify, render_template, request

BASE=Path(__file__).parent
BUNDLE=joblib.load(BASE/'model/weather_ensemble.joblib')
SCHEMA=json.loads((BASE/'model/feature_schema.json').read_text())
FEATURE_RANGES={
 'temperature_c':(-100,55),'dew_point_c':(-30,40),'humidity_pct':(0,100),'mslp_hpa':(870,1080),
 'wind_speed_kmph':(0,250),'wind_direction_deg':(0,360),'month':(1,12),'hour':(0,23),'latitude':(-90,90),'longitude':(-180,180),'slope_degree':(0,90),'distance_to_river_km':(0,500),'distance_to_coast_km':(0,1000),'drainage_density_km_per_km2':(0,20),'population_density_per_km2':(0,100000),'sat_brightness_temp_k':(180,320),'cloud_top_temp_c':(-90,40),'satellite_rainfall_estimate_mm':(0,500),'doppler_radial_velocity_ms':(-60,60),'antecedent_rainfall_72hr_mm':(0,2000),'antecedent_rainfall_7day_mm':(0,3000),'nwp_forecast_precip_mm':(0,500),'river_water_level_m':(0,30),
 'radar_reflectivity_dbz':(-10,80),'cape_jkg':(0,6000),'cloud_top_height_km':(0,20),
 'soil_moisture_pct':(0,100),'elevation_m':(-100,9000),'ground_station_rainfall_mm_24hr':(0,1000),
 'rainfall_mm_next3hr':(0,300),'is_monsoon_season':(0,1)
}
app=Flask(__name__)

def engineer(row):
    out=dict(row)
    def num(k,default=np.nan):
        try:return float(out[k]) if out.get(k) not in ('',None) else default
        except:return default
    hour=num('hour',12); month=num('month',6); wd=num('wind_direction_deg',0)
    out.update({'hour_sin':np.sin(2*np.pi*hour/24),'hour_cos':np.cos(2*np.pi*hour/24),
                'month_sin':np.sin(2*np.pi*month/12),'month_cos':np.cos(2*np.pi*month/12),
                'wind_dir_sin':np.sin(2*np.pi*wd/360),'wind_dir_cos':np.cos(2*np.pi*wd/360)})
    r1=num('ground_station_rainfall_mm_24hr',0); r2=num('rainfall_mm_next3hr',0)
    out['rain_proxy_mm']=max(r1 if np.isfinite(r1) else 0,(r2 if np.isfinite(r2) else 0)*4)
    for k,(lo,hi) in FEATURE_RANGES.items():
        if k in out:
            try: out[k]=float(np.clip(float(out[k]),lo,hi))
            except: out[k]=np.nan
    return out

def predict(payload):
    # The public UI intentionally exposes only 11 observations. The trained model
    # can still receive its original feature vector: omitted fields are filled
    # with neutral/default values and the fitted preprocessor handles them.
    defaults={
        'city':'Ranchi','season':'monsoon','month':9,'hour':12,
        'temperature_c':25.0,'humidity_pct':50.0,'mslp_hpa':1013.0,
        'wind_speed_kmph':8.0,'wind_direction_deg':0.0,'dew_point_c':15.0,
        'cloud_top_height_km':2.0,'cloud_top_temp_c':-10.0,'sat_brightness_temp_k':285.0,
        'satellite_rainfall_estimate_mm':0.0,'radar_reflectivity_dbz':0.0,'doppler_radial_velocity_ms':0.0,
        'cape_jkg':0.0,'soil_moisture_pct':30.0,'elevation_m':500.0,'slope_degree':0.0,
        'latitude':23.34,'longitude':85.31,'distance_to_river_km':10.0,'distance_to_coast_km':300.0,
        'drainage_density_km_per_km2':2.0,'population_density_per_km2':1000.0,
        'antecedent_rainfall_24hr_mm':0.0,'antecedent_rainfall_72hr_mm':0.0,'antecedent_rainfall_7day_mm':0.0,
        'nwp_forecast_precip_mm':0.0,'river_water_level_m':1.0,'rainfall_mm_next3hr':0.0,
        'is_monsoon_season':1,'terrain_type':'Riverine-Plain','land_use_type':'Urban',
        'data_source':'atmospheric_nowcast_hourly','temporal_resolution':'hourly'
    }
    merged={**defaults,**payload}
    row=engineer(merged)
    X=pd.DataFrame([{k:row.get(k,np.nan) for k in BUNDLE['feature_cols']}])
    for c in BUNDLE['categorical_cols']:
        X[c]=X[c].astype('string').fillna('Unknown').replace('','Unknown')
    Xp=BUNDLE['preprocessor'].transform(X)
    rf=BUNDLE['random_forest'].predict_proba(Xp)[0]
    xr=BUNDLE['xgboost'].predict_proba(Xp)[0]
    xp=np.zeros(6)
    for src,cid in enumerate(BUNDLE['xgboost'].classes_): xp[int(cid)]=xr[src]
    p=.45*rf+.55*xp
    i=int(np.argmax(p)); cls=BUNDLE['classes'][i]
    rain=float(row.get('rain_proxy_mm',0) or 0)
    return {'weather_condition':cls,'confidence':round(float(p[i])*100,1),'is_raining':rain>0,
            'estimated_rainfall_mm':round(rain,2),'probabilities':{c:round(float(v)*100,1) for c,v in zip(BUNDLE['classes'],p)}}

@app.get('/')
def home(): return render_template('index.html', schema=SCHEMA)

@app.post('/api/predict')
def api_predict():
    try:
        payload=request.get_json(force=True) or {}
        if not isinstance(payload,dict): raise ValueError('Input must be an object.')
        return jsonify(predict(payload))
    except Exception as e:
        return jsonify({'error':str(e)}),400

@app.get('/api/health')
def health(): return jsonify({'status':'ok','model':'Random Forest + XGBoost','classes':BUNDLE['classes']})

if __name__=='__main__': app.run(host='0.0.0.0',port=5000,debug=False)
