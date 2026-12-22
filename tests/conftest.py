import pytest


@pytest.fixture(autouse=True)
def direct_download(settings):
    # Клиент pytest работает без обратного прокси.
    settings.NGINX_MEDIA = False
