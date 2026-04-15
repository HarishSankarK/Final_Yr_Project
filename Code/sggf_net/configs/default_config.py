"""
Default configuration for Fusion-YOLOv11
Multimodal UAV-Based Object Detection Using RGB-Thermal Image Fusion
"""

# Dataset configuration
DATASET_CONFIG = {
    'num_classes': 2,
    'class_names': ['Person', 'Vehicle'],
    'input_size': 640,
    'datasets': {
        'hituav': {
            'type': 'thermal_only',
            'train_images': 2008,
            'val_images': 287,
            'classes': ['Person', 'Vehicle'],
            'yaml': 'data/hit-uav-2class/hituav_2class.yaml',
        },
        'dronergbt': {
            'type': 'paired_rgb_thermal',
            'train_images': 1445,
            'val_images': 180,
            'test_images': 1801,
            'classes': ['Person'],
            'pseudo_labels': {'Vehicle': 1877},
            'yaml': 'data/dronergbt_yolo11.yaml',
        },
        'full_combined': {
            'type': 'combined',
            'train_total': 4898,
            'val_total': 647,
            'test_total': 3602,
            'yaml': 'data/full_combined_yolo11.yaml',
        },
    },
}

# Model configuration
MODEL_CONFIG = {
    'backbone': 'resnet50',
    'pretrained': True,
    'gfem': {
        'embed_dim': 192,
        'patch_size': 32,
        'num_layers': 3,
        'num_heads': 6,
        'mlp_ratio': 4,
        'dropout': 0.1,
    },
    'fusion_type': 'concat_attention',
    'panet_out_channels': 256,
    'num_anchors': 1,
}

# Training configuration
TRAIN_CONFIG = {
    'epochs': 100,
    'batch_size': 4,
    'optimizer': 'AdamW',
    'lr': 1e-3,
    'weight_decay': 5e-4,
    'warmup_epochs': 3,
    'early_stopping_patience': 50,
    'amp': True,
    'loss_weights': {
        'box': 7.5,
        'obj': 1.0,
        'cls': 0.5,
    },
    'focal_loss': {
        'alpha': 0.25,
        'gamma': 2.0,
    },
}

# Augmentation configuration
AUGMENT_CONFIG = {
    'horizontal_flip': 0.5,
    'mosaic_prob': 0.5,
    'hsv_h': 0.015,
    'hsv_s': 0.7,
    'hsv_v': 0.4,
    'clahe_thermal': True,
    'clahe_clip_limit': 3.0,
    'clahe_tile_size': 8,
}

# Inference configuration
INFERENCE_CONFIG = {
    'conf_threshold': 0.35,
    'iou_threshold': 0.35,
    'max_detections': 300,
}
