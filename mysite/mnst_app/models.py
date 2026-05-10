from django.db import models
from django.contrib.auth.models import AbstractUser
from phonenumber_field.modelfields import PhoneNumberField
from multiselectfield import MultiSelectField

class UserProfile(AbstractUser):
    phone_number = PhoneNumberField(null=True, blank=True)
    user_image = models.ImageField(upload_to='image/', null=True, blank=True)
    USER_STATUS = (
    ('free', 'free'),
    ('pro', 'pro')
    )
    user_status = models.CharField(max_length=12, choices=USER_STATUS, default='free')
    THEME_CHOICES = (
    ('entertainment', 'entertainment'),
    ('code', 'code'),
    ('news', 'news'),
    ('work', 'work'),
    ('others', 'others')
    )
    theme = MultiSelectField(max_length=64, choices=THEME_CHOICES, max_choices=5)
    date_register = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f'{self.username}'







