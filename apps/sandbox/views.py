
from django.contrib.auth.decorators import login_required
from django.shortcuts import render


@login_required
def sandbox_home(request):
    return render(request, "sandbox/index.html")
