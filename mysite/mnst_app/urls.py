from django.urls import path
from .views import (UserProfileListAPIView, UserProfileDetailAPIView, RegisterView, CustomLoginView, LogoutView,
                    MNSTPredictAPIView, CifarPredictAPIView, FlowersPredictAPIView, VegetablesPredictAPIView)


urlpatterns = [
    path('users/', UserProfileListAPIView.as_view(), name='user-list'),
    path('users/<int:pk>/', UserProfileDetailAPIView.as_view(), name='user-detail'),
    path('register/', RegisterView.as_view(), name='register'),
    path('login/', CustomLoginView.as_view(), name='login'),
    path('logout/', LogoutView.as_view(), name='logout'),
    path('mnst_predict/', MNSTPredictAPIView.as_view(), name='mnst'),
    path('cifar_predict/', CifarPredictAPIView.as_view(), name='cifar10'),
    path('flowers_predict/', FlowersPredictAPIView.as_view(), name='flowers'),
    path('vegetables_predict/', VegetablesPredictAPIView.as_view(), name='vegetables')
]