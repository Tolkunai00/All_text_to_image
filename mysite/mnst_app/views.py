from rest_framework import generics, status
from .serializers import (UserProfileListSerializer, UserProfileDetailSerializer, UserSerializer, LoginSerializer,
                            ImageSerializer)
from .models import UserProfile
from rest_framework.response import Response
from rest_framework_simplejwt.views import TokenObtainPairView
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework.views import APIView
import torch
from torchvision import transforms
from PIL import Image
from .nn_classes import CheckImage, CifarClassifaction, FlowersVGG, VegetablesVGG
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class RegisterView(generics.CreateAPIView):
    serializer_class = UserSerializer

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.save()
        return Response(serializer.data, status=status.HTTP_201_CREATED)


class CustomLoginView(TokenObtainPairView):
    serializer_class = LoginSerializer

    def post(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        try:
            serializer.is_valid(raise_exception=True)
        except Exception:
            return Response({"detail": "Неверные учетные данные"}, status=status.HTTP_401_UNAUTHORIZED)

        user = serializer.validated_data
        return Response(serializer.data, status=status.HTTP_200_OK)


class LogoutView(generics.GenericAPIView):
    def post(self, request, *args, **kwargs):
        try:
            refresh_token = request.data["refresh"]
            token = RefreshToken(refresh_token)
            token.blacklist()
            return Response(status=status.HTTP_205_RESET_CONTENT)
        except Exception:
            return Response(status=status.HTTP_400_BAD_REQUEST)


class UserProfileListAPIView(generics.ListAPIView):
    queryset = UserProfile.objects.all()
    serializer_class = UserProfileListSerializer

    def get_queryset(self):
        return UserProfile.objects.filter(id=self.request.user.id)

class UserProfileDetailAPIView(generics.RetrieveUpdateDestroyAPIView):
    queryset = UserProfile.objects.all()
    serializer_class = UserProfileDetailSerializer

    def get_queryset(self):
        return UserProfile.objects.filter(id=self.request.user.id)



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mnst_model = CheckImage()
mnst_model.load_state_dict(torch.load(BASE_DIR / 'Pytorch_all_model/mnst_model.path', map_location=device))
mnst_model.eval()

mnist_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])


class MNSTPredictAPIView(APIView):
    def post(self, requests):
        serializer = ImageSerializer(data=requests.data)

        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        image_file = serializer.validated_data['image']

        img = Image.open(image_file).convert('RGB')
        tensor_image = mnist_transform(img).unsqueeze(0)

        with torch.no_grad():
            result = mnst_model(tensor_image)
            pred =  torch.argmax(result, dim=1).item()

        return Response({'predict': int(pred)})



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cifar_model = CifarClassifaction()
cifar_model.load_state_dict(torch.load(BASE_DIR / 'Pytorch_all_model/cifar_model (3).pth', map_location=device))
cifar_model.eval()


cifar_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']


class CifarPredictAPIView(APIView):
    def post(self, requests):
        serializer = ImageSerializer(data=requests.data)

        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        image_file = serializer.validated_data['image']

        img = Image.open(image_file).convert('RGB')
        tensor_image = cifar_transform(img).unsqueeze(0)

        with torch.no_grad():
            result = cifar_model(tensor_image)
            pred =  torch.argmax(result, dim=1).item()
            prediction = classes[pred]


        return Response({'predict': prediction})


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
flowers_model = FlowersVGG()
flowers_model.load_state_dict(torch.load(BASE_DIR / 'Pytorch_all_model/flowers_model.pth', map_location=device))
flowers_model.eval()

flowers_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

classes = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']


class FlowersPredictAPIView(APIView):
    def post(self, requests):
        serializer = ImageSerializer(data=requests.data)

        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        image_file = serializer.validated_data['image']

        img = Image.open(image_file).convert('RGB')
        tensor_image = flowers_transform(img).unsqueeze(0)

        with torch.no_grad():
            result = flowers_model(tensor_image)
            pred =  torch.argmax(result, dim=1).item()
            prediction = classes[pred]


        return Response({'predict': prediction})


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vegetables_model = VegetablesVGG()
vegetables_model.load_state_dict(torch.load(BASE_DIR / 'Pytorch_all_model/vegetables_model.pth', map_location=device))
vegetables_model.eval()

vegetables_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

classes = ['carrot', 'cucumber', 'onion', 'potato', 'tomato']

class VegetablesPredictAPIView(APIView):
    def post(self, requests):
        serializer = ImageSerializer(data=requests.data)

        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        image_file = serializer.validated_data['image']

        img = Image.open(image_file).convert('RGB')
        tensor_image = vegetables_transform(img).unsqueeze(0)

        with torch.no_grad():
            result = vegetables_model(tensor_image)
            pred =  torch.argmax(result, dim=1).item()
            prediction = classes[pred]


        return Response({'predict': prediction})