set -eu
python manage.py migrate --noinput
python manage.py collectstatic --noinput
python manage.py setup_roles
python manage.py shell -c "from apps.courses.models import Course; from django.core.management import call_command; Course.objects.exists() or call_command('loaddata', 'fixtures/course.json')"
python manage.py check --deploy --fail-level ERROR
exec gunicorn config.wsgi:application --bind 0.0.0.0:8000 --workers 2 --timeout 120 --access-logfile -
