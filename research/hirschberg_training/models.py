def make_localizer(torch):
    from scripts.hirschberg_localizer import network
    return network(torch, spatial_logits=True, targets=12)


def make_classifier(torch, backbone='cnn'):
    if backbone not in ('cnn', 'resnet18', 'resnet50'):
        raise ValueError('Unsupported classifier backbone: ' + backbone)
    nn = torch.nn

    class ImageGeometryClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            if backbone in ('resnet18', 'resnet50'):
                from research.hirschberg_localization.resnet_reference import resnet
                self.image = resnet(backbone)
                self.image.fc = nn.Identity()
                image_features = 512 if backbone == 'resnet18' else 2048
            else:
                blocks = []
                for before, after in ((3, 16), (16, 32), (32, 64), (64, 128)):
                    blocks.extend([nn.Conv2d(before, after, 3, stride=2, padding=1), nn.GroupNorm(4, after), nn.SiLU()])
                self.image = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
                image_features = 128
            self.geometry = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Dropout(.25))
            self.head = nn.Sequential(nn.Linear(image_features + 32, 64), nn.SiLU(), nn.Dropout(.5), nn.Linear(64, 3))

        def forward(self, image, geometry):
            return self.head(torch.cat((self.image(image), self.geometry(geometry)), dim=1))

    return ImageGeometryClassifier()
