import json
from analysis.pipeline import run_full_pipeline

from functools import wraps
import os

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from flask_login import (
    LoginManager,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from PIL import Image, UnidentifiedImageError
from sqlalchemy import text
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from forms import LoginForm, RegisterForm
from models import Student, User, db

import numpy as np
import pandas as pd

app = Flask(__name__, instance_relative_config=True)
os.makedirs(app.instance_path, exist_ok=True)

app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'my-secret-key')
app.config['SQLALCHEMY_DATABASE_URI'] = (
    'sqlite:///' + os.path.join(app.instance_path, 'app.db')
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(app.static_folder, 'uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(app.static_folder, 'outputs')
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}
ALLOWED_MIME_TYPES = {'image/jpeg', 'image/png'}

# Research metadata (REN-03: Cloud Cover Interference)
PROJECT_CONTEXT = {
    'project_title': 'Cloud Cover Interference Analysis in Solar Power Generation',
    'topic_id': 'REN-03',
    'dataset_source': 'Solar Power Generation Data (Kaggle - Plant 1 & Plant 2 Generation + Weather CSVs)',
    'selected_subset': 'Daytime Solar Observations with Irradiance & Power Readings',
    'engineering_problem': (
        'Fluctuations in cloud cover and solar irradiance cause rapid power variability and '
        'reduced energy yield in photovoltaic systems, complicating grid stability and generation forecasting.'
    ),
    'application_purpose': (
        'Provide an authenticated Flask web application featuring an automated 8-stage data pipeline, '
        'cleaned dataset explorer, statistical analytics, three static plots, and two playable animations.'
    ),
}

db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = 'signin'
login_manager.login_message = 'Please sign in to access this protected page.'


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def allowed_file(filename):
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def is_admin():
    return (
        current_user.is_authenticated
        and getattr(current_user, 'role', 'viewer') == 'admin'
    )


def admin_required(f):
    @wraps(f)
    @login_required
    def decorated_function(*args, **kwargs):
        if not is_admin():
            flash('Permission denied. Admin access required.')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated_function


# =========================================
# Public & Auth Routes (Matches Templates)
# =========================================
@app.route('/')
def home():
    return render_template('home.html', **PROJECT_CONTEXT)


@app.route('/about')
def about():
    return render_template('about.html', **PROJECT_CONTEXT)


@app.route('/contact')
def contact():
    return render_template('contact.html', **PROJECT_CONTEXT)


@app.route('/signup', methods=['GET', 'POST'])
@app.route('/register', methods=['GET', 'POST'])
def signup():
    form = RegisterForm()
    if form.validate_on_submit():
        email_clean = form.email.data.strip().lower()
        existing_user = User.query.filter_by(email=email_clean).first()
        if existing_user:
            flash('Email already registered.')
            return redirect(url_for('signup'))

        hashed_pw = generate_password_hash(form.password.data)
        user = User(
            email=email_clean,
            password_hash=hashed_pw,
            role='viewer',
        )
        db.session.add(user)
        db.session.commit()

        flash('Registration successful! Please sign in.')
        return redirect(url_for('signin'))

    return render_template('signup.html', form=form, **PROJECT_CONTEXT)


@app.route('/signin', methods=['GET', 'POST'])
@app.route('/login', methods=['GET', 'POST'])
def signin():
    form = LoginForm()
    if form.validate_on_submit():
        email_clean = form.email.data.strip().lower()
        user = User.query.filter_by(email=email_clean).first()
        if user and check_password_hash(user.password_hash, form.password.data):
            login_user(user)
            flash('Logged in successfully.')
            next_page = request.args.get('next')
            return redirect(next_page or url_for('dashboard'))

        flash('Invalid email or password.')

    return render_template('signin.html', form=form, **PROJECT_CONTEXT)


@app.route('/signout')
@app.route('/logout')
@login_required
def signout():
    logout_user()
    flash('You have been signed out.')
    return render_template('signout.html', **PROJECT_CONTEXT)


# =========================================
# Protected Research Views & Outputs
# =========================================

def _execute_ren03_pipeline():
    gen_path = os.path.join(app.root_path, 'data', 'Plant_1_Generation_Data.csv')
    weather_path = os.path.join(app.root_path, 'data', 'Plant_1_Weather_Sensor_Data.csv')
    run_full_pipeline(
        gen_csv_path=gen_path,
        weather_csv_path=weather_path,
        out_dir=app.config['OUTPUT_FOLDER'],
        plant_id=None,
        ddof=1,
    )

@app.route('/run-analysis', methods=['POST'])
@login_required
def run_analysis():
    try:
        _execute_ren03_pipeline()
        flash('8-stage REN-03 pipeline completed and exported outputs successfully.')
    except (FileNotFoundError, ValueError, KeyError) as exc:
        flash(f'Pipeline error: {exc}')
    return redirect(url_for('dashboard'))

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    cleaned_csv_path = os.path.join(app.config['OUTPUT_FOLDER'], 'cleaned_dataset.csv')
    report_path = os.path.join(app.config['OUTPUT_FOLDER'], 'pipeline_report.json')

    if request.method == 'POST':
        try:
            _execute_ren03_pipeline()
            flash('Analysis pipeline refreshed and outputs regenerated successfully.')
        except (FileNotFoundError, ValueError, KeyError) as exc:
            flash(f'Could not refresh analysis pipeline: {exc}')
        return redirect(url_for('dashboard'))

    final_row_count = 0
    analytics_results = []
    static_plots = []
    animations = []

    if os.path.exists(report_path):
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)

            summary = report_data.get('summary', {})
            analytics = report_data.get('analytics', {})
            final_row_count = summary.get('final_rows', 0)

            ac_stats = analytics.get('ac_power', {})
            irr_stats = analytics.get('irradiation', {})
            high_grp = analytics.get('high_irradiance_group', {})
            low_grp = analytics.get('low_irradiance_group', {})
            ddof_val = analytics.get('ddof', 1)

            if ac_stats and irr_stats:
                analytics_results = [
                    {
                        'category': 'Descriptive Statistics',
                        'variable': 'AC Power (kW) & Irradiance (kW/m²)',
                        'metrics': (
                            f"AC mean={ac_stats.get('mean')} kW, med={ac_stats.get('median')} kW, "
                            f"SD={ac_stats.get('std')} kW, var={ac_stats.get('var')} kW² (n={ac_stats.get('count')}, ddof={ddof_val}); "
                            f"Irr mean={irr_stats.get('mean')} kW/m², med={irr_stats.get('median')} kW/m²"
                        ),
                        'interpretation': (
                            'Captures central tendency and dispersion across daytime observations; '
                            'differences between mean and median reflect irradiance and cloud-induced fluctuations.'
                        ),
                    },
                    {
                        'category': 'Distribution & Spread',
                        'variable': 'AC Power (kW) & Irradiance (kW/m²)',
                        'metrics': (
                            f"AC IQR={ac_stats.get('iqr')} kW, skew={ac_stats.get('skewness')}; "
                            f"Irr IQR={irr_stats.get('iqr')} kW/m², skew={irr_stats.get('skewness')}"
                        ),
                        'interpretation': (
                            'Interquartile range and skewness indicate asymmetry and concentration across intervals '
                            'without letting extreme values distort typical daytime behavior.'
                        ),
                    },
                    {
                        'category': 'Outlier Assessment (IQR)',
                        'variable': 'AC Power (kW) [1.5 × IQR Flag]',
                        'metrics': f"Flagged observations: {summary.get('iqr_outliers_flagged', 0)}",
                        'interpretation': (
                            'Flagged points are retained for inspection rather than automatically discarded; '
                            'statistical flags may reflect rapid irradiance shifts or sensor/operating variations.'
                        ),
                    },
                    {
                        'category': 'Correlation',
                        'variable': 'Irradiance (kW/m²) vs. AC Power (kW)',
                        'metrics': f"Pearson r = {analytics.get('pearson_r_irr_ac')}",
                        'interpretation': (
                            'Measures linear association between solar irradiance and AC generation in the filtered daytime subset; '
                            'association alone does not establish causal attribution without accounting for system state.'
                        ),
                    },
                    {
                        'category': 'Group Comparison',
                        'variable': f"High vs. Low/Attenuated Irradiance (split @ {analytics.get('irr_threshold')} kW/m²)",
                        'metrics': (
                            f"High Irradiance (n={high_grp.get('n')}): mean AC = {high_grp.get('mean_ac')} kW | "
                            f"Low/Attenuated (n={low_grp.get('n')}): mean AC = {low_grp.get('mean_ac')} kW"
                        ),
                        'interpretation': (
                            'Compares daytime output between higher-irradiance intervals and lower/cloud-attenuated intervals '
                            'using irradiance as a documented proxy indicator.'
                        ),
                    },
                ]

            static_plots = [
                {
                    'title': '1. AC Power Output vs. Solar Irradiance',
                    'filename': 'static_plot_1.png',
                    'finding': 'Higher irradiance generally corresponds to higher AC generation, while vertical scatter reflects variable cloud/operating conditions at similar irradiance levels.',
                    'metadata': 'AC Power (kW), Irradiance (kW/m²); High vs. Low/Attenuated Irradiance groups; daytime subset (06:00–18:00).',
                },
                {
                    'title': '2. AC Power Distribution Across Irradiance Regimes',
                    'filename': 'static_plot_2.png',
                    'finding': 'Lower-irradiance (cloud-attenuated) intervals show substantially reduced median AC power compared to higher-irradiance intervals.',
                    'metadata': 'AC Power (kW); Cloud-Attenuated vs. High Irradiance regimes; daytime subset.',
                },
                {
                    'title': '3. Mean Daytime AC Power & Irradiance by Hour',
                    'filename': 'static_plot_3.png',
                    'finding': 'Both mean irradiance and mean AC power rise toward midday and taper toward evening across the filtered daytime hours.',
                    'metadata': 'Mean AC Power (kW) & Mean Irradiance (kW/m²); 24h clock hours (06:00–18:00).',
                },
            ]

            anim_candidates = [
                {
                    'title': '1. Chronological AC Power Progression',
                    'filename': 'animation_1_daily_profile.html',
                    'finding': 'Shows step-by-step fluctuations in AC power output across consecutive daytime timestamps.',
                    'frame_meaning': 'Frames step chronologically through daytime observation intervals (15-min sampling).',
                },
                {
                    'title': '2. Hourly Mean AC Power by Irradiance Regime',
                    'filename': 'animation_2_regime_comparison.html',
                    'finding': 'Illustrates how the gap between higher-irradiance and cloud-attenuated mean AC power evolves across daytime hours.',
                    'frame_meaning': 'Frames progress hour-by-hour across the 24-hour daytime window (06:00–18:00).',
                },
            ]
            animations = [
                a for a in anim_candidates
                if os.path.exists(os.path.join(app.config['OUTPUT_FOLDER'], a['filename']))
            ]
        except (OSError, json.JSONDecodeError) as exc:
            flash(f'Could not load pipeline report: {exc}')

    return render_template(
        'dashboard.html',
        cleaned_csv_available=os.path.exists(cleaned_csv_path),
        final_row_count=final_row_count,
        analytics_results=analytics_results,
        static_plots=static_plots,
        animations=animations,
        **PROJECT_CONTEXT,
    )
@app.route('/dataset')
@login_required
def dataset():
    cleaned_csv_path = os.path.join(app.config['OUTPUT_FOLDER'], 'cleaned_dataset.csv')
    report_path = os.path.join(app.config['OUTPUT_FOLDER'], 'pipeline_report.json')

    summary = {}
    stats_summary = []
    preview_columns = []
    preview_rows = []
    df_clean = None

    default_transformations = [
        {
            'name': 'Timestamp Standardization & Daytime Filtering',
            'detail': 'Parsed timestamps, aligned grouped generation and weather records, and filtered to the 06:00–18:00 daytime solar window.',
        },
        {
            'name': 'Numeric Coercion & Unit Alignment',
            'detail': 'Coerced power, irradiance, and temperature fields to numeric values and aligned measurement units for NumPy/Pandas analysis.',
        },
        {
            'name': 'Sample Dispersion & Central Tendency (ddof=1)',
            'detail': 'Computed count, mean, median, sample standard deviation (ddof=1), and sample variance (ddof=1) across solar and thermal variables.',
        },
        {
            'name': 'IQR Outlier Flagging & Preview Float Rounding',
            'detail': 'Flagged AC power anomalies via IQR (outlier_iqr_ac) for inspection and rounded preview floats to 3 decimal places for compact display.',
        },
    ]

    if os.path.exists(cleaned_csv_path):
        try:
            df_clean = pd.read_csv(cleaned_csv_path)
            preview_columns = list(df_clean.columns)
            df_preview = df_clean.head(8).copy()
            float_cols = df_preview.select_dtypes(include=['float']).columns
            df_preview[float_cols] = df_preview[float_cols].round(3)
            preview_rows = df_preview.fillna('').to_dict(orient='records')
        except (OSError, pd.errors.EmptyDataError) as exc:
            flash(f'Could not load cleaned dataset preview: {exc}')

    if os.path.exists(report_path):
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)

            summary = report_data.get('summary', {}) or {}
            analytics = report_data.get('analytics', {}) or {}

            metric_specs = [
                ('ac_power', 'AC Power (AC_POWER)', 'AC_POWER'),
                ('dc_power', 'DC Power (DC_POWER)', 'DC_POWER'),
                ('irradiation', 'Solar Irradiation (IRRADIATION)', 'IRRADIATION'),
                ('module_temperature', 'Module Temperature (MODULE_TEMPERATURE)', 'MODULE_TEMPERATURE'),
                ('ambient_temperature', 'Ambient Temperature (AMBIENT_TEMPERATURE)', 'AMBIENT_TEMPERATURE'),
            ]

            for key, label, col_name in metric_specs:
                block = analytics.get(key)
                if isinstance(block, dict) and block:
                    row_count = block.get('count', block.get('n'))
                    if row_count in (None, '') and df_clean is not None and col_name in df_clean.columns:
                        row_count = int(pd.to_numeric(df_clean[col_name], errors='coerce').dropna().count())

                    stats_summary.append({
                        'label': label,
                        'count': row_count if row_count is not None else '',
                        'mean': block.get('mean', ''),
                        'median': block.get('median', ''),
                        'std': block.get('std', block.get('sd', '')),
                        'var': block.get('var', block.get('variance', '')),
                    })
                elif df_clean is not None and col_name in df_clean.columns:
                    s = pd.to_numeric(df_clean[col_name], errors='coerce').dropna()
                    if not s.empty:
                        stats_summary.append({
                            'label': label,
                            'count': int(s.count()),
                            'mean': round(float(s.mean()), 3),
                            'median': round(float(s.median()), 3),
                            'std': round(float(s.std(ddof=1)), 3),
                            'var': round(float(s.var(ddof=1)), 3),
                        })

                        
        except (OSError, json.JSONDecodeError) as exc:
            flash(f'Could not read pipeline report: {exc}')

    raw_transformations = report_data.get('transformations') if isinstance(report_data, dict) else None
    transformations = (
        raw_transformations
        if isinstance(raw_transformations, list) and raw_transformations
        else default_transformations
    )

    return render_template(
        'dataset.html',
        summary=summary,
        gen_grouped_rows=summary.get('gen_grouped_rows', 0),
        weather_grouped_rows=summary.get('weather_grouped_rows', 0),
        stats_summary=stats_summary,
        preview_columns=preview_columns,
        preview_rows=preview_rows,
        cleaned_csv_available=os.path.exists(cleaned_csv_path),
        **PROJECT_CONTEXT,
    )


@app.route('/outputs/<path:filename>')
@login_required
def protected_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=False)


@app.route('/outputs/download/<path:filename>')
@login_required
def download_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=True)

# =========================================
# Lab 10 Student, Admin & Profile Routes
# =========================================
@app.route('/students')
@login_required
def students():
    student_list = Student.query.order_by(Student.full_name).all()
    return render_template('students.html', students=student_list)


@app.route('/add-student', methods=['POST'])
@admin_required
def add_student():
    name = request.form.get('name', '').strip()
    email = request.form.get('email', '').strip()

    if not name or not email:
        flash('Please complete all student fields.')
        return redirect(url_for('students'))

    existing_student = Student.query.filter_by(email=email).first()
    if existing_student:
        flash('Student email already exists.')
        return redirect(url_for('students'))

    student = Student(full_name=name, email=email)
    db.session.add(student)
    db.session.commit()
    flash('Student added successfully!')
    return redirect(url_for('students'))


@app.route('/delete-student/<int:student_id>', methods=['POST'])
@admin_required
def delete_student(student_id):
    student = db.session.get(Student, student_id)
    if student is None:
        flash('Student not found.')
        return redirect(url_for('students'))

    db.session.delete(student)
    db.session.commit()
    flash('Student deleted successfully!')
    return redirect(url_for('students'))


@app.route('/admin')
@admin_required
def admin_dashboard():
    users = User.query.order_by(User.id).all()
    return render_template('admin.html', users=users)


@app.route('/admin/toggle-role/<int:user_id>', methods=['POST'])
@admin_required
def toggle_user_role(user_id):
    user = db.session.get(User, user_id)
    if user is None:
        flash('User not found.')
        return redirect(url_for('admin_dashboard'))

    if user.id == current_user.id:
        flash('You cannot change your own role.')
        return redirect(url_for('admin_dashboard'))

    user.role = 'viewer' if user.role == 'admin' else 'admin'
    db.session.commit()
    flash(f"Updated {user.email} to '{user.role}'.")
    return redirect(url_for('admin_dashboard'))


@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    user = db.session.get(User, current_user.id)

    if request.method == 'POST':
        display_name = request.form.get('display_name', '').strip()
        if not display_name:
            flash('Display name cannot be empty.')
            return redirect(url_for('profile'))

        user.display_name = display_name
        uploaded_file = request.files.get('profile_image')

        if uploaded_file and uploaded_file.filename:
            safe_name = secure_filename(uploaded_file.filename)
            if not safe_name or not allowed_file(safe_name):
                flash('Only .jpg, .jpeg, and .png files are allowed.')
                return redirect(url_for('profile'))

            if uploaded_file.mimetype not in ALLOWED_MIME_TYPES:
                flash('Invalid image MIME type.')
                return redirect(url_for('profile'))

            try:
                uploaded_file.stream.seek(0)
                image = Image.open(uploaded_file.stream)
                image_format = image.format
                image.verify()

                valid_formats = {
                    'JPEG': ('jpg', 'jpeg'),
                    'PNG': ('png',),
                }
                extension = safe_name.rsplit('.', 1)[1].lower()
                if (
                    image_format not in valid_formats
                    or extension not in valid_formats[image_format]
                ):
                    flash('Image content does not match its file extension.')
                    return redirect(url_for('profile'))

                uploaded_file.stream.seek(0)
                stored_filename = f'user_{user.id}_{safe_name}'
                save_path = os.path.join(app.config['UPLOAD_FOLDER'], stored_filename)
                uploaded_file.save(save_path)
                user.image_filename = stored_filename
            except (UnidentifiedImageError, OSError):
                flash('The uploaded file is not a valid image.')
                return redirect(url_for('profile'))

        db.session.commit()
        flash('Profile updated successfully!')
        return redirect(url_for('profile'))

    return render_template('profile.html', user=user)


@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html', **PROJECT_CONTEXT), 404


def initialize_database():
    with app.app_context():
        db.create_all()
        table_name = User.__tablename__
        columns = [
            row[1]
            for row in db.session.execute(
                text(f'PRAGMA table_info({table_name})')
            ).fetchall()
        ]
        if 'role' not in columns:
            db.session.execute(
                text(
                    f"ALTER TABLE {table_name} "
                    "ADD COLUMN role VARCHAR(20) DEFAULT 'viewer' NOT NULL"
                )
            )
        if 'display_name' not in columns:
            db.session.execute(
                text(
                    f"ALTER TABLE {table_name} "
                    'ADD COLUMN display_name VARCHAR(150)'
                )
            )
        if 'image_filename' not in columns:
            db.session.execute(
                text(
                    f"ALTER TABLE {table_name} "
                    'ADD COLUMN image_filename VARCHAR(255)'
                )
            )
        db.session.commit()




initialize_database()

if __name__ == '__main__':
    app.run(debug=True)