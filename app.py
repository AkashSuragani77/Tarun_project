import os, sqlite3, datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, flash, redirect, send_file

app = Flask(__name__)
app.secret_key = "cpd_capstone_project_v2"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'database', 'crime.db')
CHART_DIR = os.path.join(BASE_DIR, 'static', 'charts')
DATA_DIR = os.path.join(BASE_DIR, 'data')

os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'database'), exist_ok=True)

def get_db_conn():
    """Returns a connection to the SQLite database."""
    return sqlite3.connect(DB_PATH)

def get_db_status():
    """Helper to get SQLite metadata for the dashboard widgets."""
    status = {"connected": False, "tables": 0, "views": 0, "health": "Unknown", "last_refresh": "N/A"}
    try:
        if os.path.exists(DB_PATH):
            conn = get_db_conn()
            cursor = conn.cursor()
            cursor.execute("SELECT count(*) FROM sqlite_master WHERE type='table'")
            status["tables"] = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM sqlite_master WHERE type='view'")
            status["views"] = cursor.fetchone()[0]
            status["connected"] = True
            status["health"] = "Stable"
            status["last_refresh"] = datetime.datetime.now().strftime("%H:%M:%S")
            conn.close()
    except Exception as e:
        status["connected"] = False
        status["health"] = "Error"
    return status

def load_and_clean_data():
    """
    Optimized data loader. 
    Loads and cleans the Chicago Crime Dataset for use in Pandas analytics.
    """
    csv_path = os.path.join(DATA_DIR, "chicago_crime_dataset.csv")
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(csv_path)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df.fillna({"location_desc": "UNKNOWN", "ward_no": 0, "community_code": 0}, inplace=True)
        
        # Standardize Strings
        for col in ["primary_type", "description", "location_desc"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
                
        # Feature Engineering
        df["year"] = df["date"].dt.year
        df["Month_Num"] = df["date"].dt.month
        df["Month_Name"] = df["date"].dt.month_name()
        df["DayOfWeek"] = df["date"].dt.day_name()
        df["Hour"] = df["date"].dt.hour
        return df
    except Exception as e:
        print(f"Error cleaning data: {e}")
        return pd.DataFrame()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    df = load_and_clean_data()
    db_info = get_db_status()
    
    if df.empty:
        flash("Dataset not found. Please process data in UC1.")
        return render_template('dashboard.html', stats=None, filters={})

    # Get Filter Parameters
    f_year = request.args.get('year')
    f_type = request.args.get('type')
    f_comm = request.args.get('community')

    # Apply Dynamic Filtering
    if f_year and f_year != 'All':
        df = df[df['year'] == int(f_year)]
    if f_type and f_type != 'All':
        df = df[df['primary_type'] == f_type]
    if f_comm and f_comm != 'All':
        df = df[df['community_code'] == float(f_comm)]

    total_incidents = len(df)
    arrest_count = len(df[df['arrest'].astype(str).str.upper() == 'TRUE'])
    
    # Calculate filtered lists for the UI dropdowns
    full_df = load_and_clean_data()
    filter_options = {
        "years": sorted(full_df['year'].unique().tolist(), reverse=True),
        "types": sorted(full_df['primary_type'].unique().tolist()),
        "communities": sorted(full_df['community_code'].unique().tolist())
    }

    stats = {
        "total_crimes": total_incidents,
        "total_arrests": arrest_count,
        "arrest_rate": round((arrest_count / total_incidents) * 100, 1) if total_incidents > 0 else 0,
        "unique_types": df['primary_type'].nunique(),
        "rows": df.shape[0],
        "cols": df.shape[1],
        "db_status": db_info,
        "min_year": int(df['year'].min()) if not df.empty else 0,
        "max_year": int(df['year'].max()) if not df.empty else 0
    }
    
    return render_template('dashboard.html', stats=stats, filters=filter_options)

@app.route('/usecase1')
def usecase1():
    df = load_and_clean_data()
    preview = df.head(10).to_html(classes='table table-hover table-striped table-sm', index=False)
    info = {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "missing": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict()
    }
    return render_template('usecase1.html', preview=preview, info=info)

@app.route('/run_uc1', methods=['POST'])
def run_uc1():
    try:
        df = load_and_clean_data()
        conn = get_db_conn()
        df.to_sql("crime_data", conn, if_exists="replace", index=False)
        conn.close()
        flash("Dataset Load Success: Data cleaned and synchronized with SQLite database.")
    except Exception as e:
        flash(f"Error during ingestion: {str(e)}")
    return redirect('/usecase1')

@app.route('/usecase2')
def usecase2():
    df = load_and_clean_data()
    if df.empty: return redirect('/usecase1')
    
    plt.rcParams['figure.figsize'] = (10, 6)
    sns.set_theme(style="whitegrid")

    # Trend Chart
    plt.figure()
    df.groupby('year').size().plot(kind='line', marker='o', color='#002D62', linewidth=3)
    plt.title("Yearly Crime Trend Analysis")
    plt.savefig(os.path.join(CHART_DIR, 'uc2_trend.png'))
    plt.close()

    # Category Chart
    plt.figure()
    top10 = df['primary_type'].value_counts().head(10)
    sns.barplot(x=top10.values, y=top10.index, palette='viridis')
    plt.title("Volume by Crime Category")
    plt.savefig(os.path.join(CHART_DIR, 'uc2_categories.png'))
    plt.close()

    # Arrest Pie
    plt.figure()
    df['arrest'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['#ff9999','#66b3ff'])
    plt.title("Arrest vs Non-Arrest Ratio")
    plt.savefig(os.path.join(CHART_DIR, 'uc2_arrest.png'))
    plt.close()

    # Heatmap
    plt.figure(figsize=(12, 8))
    order = ['Monday','Tuesday', 'Wednesday','Thursday', 'Friday','Saturday', 'Sunday']
    heat = pd.pivot_table(df, index="Month_Num", columns="DayOfWeek", aggfunc="size", fill_value=0)
    sns.heatmap(heat[order], cmap="YlGnBu", annot=True, fmt='d')
    plt.title("Temporal Density: Month vs Day")
    plt.savefig(os.path.join(CHART_DIR, 'uc2_heatmap.png'))
    plt.close()

    flash("Visualizations Refresh Success: All analytical charts generated.")
    return render_template('usecase2.html')

@app.route('/usecase3')
def usecase3():
    df = load_and_clean_data()
    if df.empty: return redirect('/usecase1')
    
    # Hourly Line
    plt.figure()
    df.groupby('Hour').size().plot(kind='line', marker='s', color='#d9534f')
    plt.title("Incident Intensity by Hour of Day")
    plt.savefig(os.path.join(CHART_DIR, 'uc3_hourly.png'))
    plt.close()

    # Community Outliers Boxplot
    plt.figure()
    counts = df.groupby('community_code').size()
    sns.boxplot(x=counts.values, color='#5bc0de')
    plt.title("Statistical Outliers by Community Area")
    plt.savefig(os.path.join(CHART_DIR, 'uc3_boxplot.png'))
    plt.close()

    # Correlation
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
    plt.title("Feature Correlation Matrix")
    plt.savefig(os.path.join(CHART_DIR, 'uc3_correlation.png'))
    plt.close()

    stats = {
        "mean": round(counts.mean(), 2),
        "median": round(counts.median(), 2),
        "peak_hour": df.groupby('Hour').size().idxmax(),
        "outlier_area": "Community Area 25 & 8"
    }
    return render_template('usecase3.html', stats=stats)

@app.route('/usecase4')
def usecase4():
    try:
        conn = get_db_conn()
        yearly = pd.read_sql("SELECT year, COUNT(*) as total_crimes FROM crime_data GROUP BY year", conn)
        top5 = pd.read_sql("""SELECT primary_type, COUNT(*) as count FROM crime_data 
                            GROUP BY primary_type ORDER BY count DESC LIMIT 5""", conn)
        
        cursor = conn.cursor()
        cursor.execute("CREATE VIEW IF NOT EXISTS vw_crime_summary AS SELECT primary_type, count(*) as count FROM crime_data GROUP BY primary_type")
        conn.commit()
        
        view_data = pd.read_sql("SELECT * FROM vw_crime_summary ORDER BY count DESC LIMIT 5", conn)
        conn.close()
        return render_template('usecase4.html', yearly=yearly.to_html(classes='table table-dark', index=False), 
                             top5=top5.to_html(classes='table table-primary', index=False), 
                             view_data=view_data.to_html(classes='table table-striped', index=False))
    except:
        flash("Database Error: Ensure UC1 is completed first.")
        return redirect('/usecase1')

@app.route('/export/<report_type>')
def export_csv(report_type):
    df = load_and_clean_data()
    filename = f"{report_type}.csv"
    path = os.path.join(BASE_DIR, filename)
    
    if report_type == "yearly_report":
        df.groupby('year').size().reset_index(name='count').to_csv(path, index=False)
    elif report_type == "arrest_report":
        df['arrest'].value_counts().to_csv(path)
    else:
        df.to_csv(path, index=False)
    
    flash(f"Download Started: {filename} generated successfully.")
    return send_file(path, as_attachment=True)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/reports')
def reports():
    return render_template('reports.html')

if __name__ == '__main__':
    app.run(debug=True)