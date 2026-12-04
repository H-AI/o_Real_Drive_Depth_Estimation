_base_ = [
    '../_base_/models/binsformer.py',
    '../_base_/default_runtime.py',
]

model = dict(
    pretrained='https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window7_224_22k.pth', # noqa
    backbone=dict(
        embed_dims=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=7),
    decode_head=dict(
        type='BinsFormerDecodeHead',
        class_num=None,
        in_channels=[192, 384, 768, 1536],
        conv_dim=512,
        min_depth=1e-3,
        max_depth=254,
        n_bins=64,
        index=[0, 1, 2, 3],
        trans_index=[1, 2, 3],  # select index for cross-att
        loss_decode=dict(type='SigLoss', valid_mask=True, loss_weight=1.0),
        with_loss_chamfer=False,  # do not use chamfer loss
        loss_chamfer=dict(type='BinsChamferLoss', loss_weight=1e-1),
        classify=False,  # class embedding
        loss_class=dict(type='CrossEntropyLoss', loss_weight=1e-2),
        norm_cfg=dict(type='BN', requires_grad=True),
        transformer_encoder=dict(  # default settings
            type='PureMSDEnTransformer',
            num_feature_levels=3,
            encoder=dict(
                type='DetrTransformerEncoder',
                num_layers=6,
                transformerlayers=dict(
                    type='BaseTransformerLayer',
                    attn_cfgs=dict(
                        type='MultiScaleDeformableAttention',
                        embed_dims=512,
                        num_levels=3,
                        num_points=8),
                    ffn_cfgs=dict(
                        embed_dims=512,
                        feedforward_channels=1024,
                        ffn_dropout=0.1,),
                    # feedforward_channels=1024,
                    # ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'ffn', 'norm')))),
        positional_encoding=dict(
            type='SinePositionalEncoding', num_feats=256, normalize=True),
        transformer_decoder=dict(
            type='PixelTransformerDecoder',
            return_intermediate=True,
            num_layers=9,
            num_feature_levels=3,
            hidden_dim=512,
            operation='%',
            transformerlayers=dict(
                type='PixelTransformerDecoderLayer',
                attn_cfgs=dict(
                    type='MultiheadAttention',
                    embed_dims=512,
                    num_heads=8,
                    dropout=0.0),
                ffn_cfgs=dict(
                    feedforward_channels=2048,
                    ffn_drop=0.0),
                operation_order=(
                    'cross_attn', 'norm', 'self_attn', 'norm', 'ffn', 'norm'
                )
            )
        )
    ),
    train_cfg=dict(
        aux_loss=True,
        aux_index=[2, 5],
        aux_weight=[1/4, 1/2]
    ),
    test_cfg=dict(mode='whole')
)

# dataset settings
dataset_type = 'RealDriveDataset'
data_root = 'data/real_drive'
imsize = 600
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='DepthLoadAnnotations'),
    dict(type='Resize', img_scale=(imsize, imsize), keep_ratio=False),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='ColorAug',
        prob=0.5,
        gamma_range=[0.9, 1.1],
        brightness_range=[0.9, 1.1],
        color_range=[0.9, 1.1]
    ),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'depth_gt']),
    # dict(
    #     type='Collect',
    #     keys=['img', 'depth_gt'],
    #     meta_keys=(
    #         'filename', 'ori_filename', 'ori_shape',
    #         'img_shape', 'pad_shape', 'scale_factor',
    #         'flip', 'flip_direction', 'img_norm_cfg',
    #     ),
    # ),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', img_scale=(imsize, imsize), keep_ratio=False),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(imsize, imsize),
        flip=True,
        flip_direction='horizontal',
        transforms=[
            dict(type='RandomFlip', direction='horizontal'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
            # dict(
            #     type='Collect',
            #     keys=['img'],
            #     meta_keys=(
            #         'filename', 'ori_filename', 'ori_shape',
            #         'img_shape', 'pad_shape', 'scale_factor',
            #         'flip', 'flip_direction', 'img_norm_cfg',
            #     )
            # ),
        ]
    )
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        pipeline=train_pipeline,
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        pipeline=test_pipeline,
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        pipeline=test_pipeline,
    )
)


# optimizer and scheduler
# no weight decay for position embedding & layer norm in backbone
max_lr = 1e-4
optimizer = dict(
    type='AdamW',
    lr=max_lr,
    betas=(0.9, 0.999),
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'relative_position_bias_table': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
        }
    )
)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=4000,
    gamma=0.5,
    min_lr=1e-7,
)
# lr_config = dict(
#     policy='OneCycle',
#     max_lr=max_lr,
#     warmup_iters=1600 * 8,
#     div_factor=25,
#     final_div_factor=100,
#     by_epoch=False
# )
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
# runtime settings
runner = dict(type='IterBasedRunner', max_iters=1600 * 24)
checkpoint_config = dict(by_epoch=False, max_keep_ckpts=2, interval=1600)
evaluation = dict(
    by_epoch=False,
    start=0,
    interval=800,
    pre_eval=True,
    rule='less',
    save_best='abs_rel',
    greater_keys=("a1", "a2", "a3"),
    less_keys=("abs_rel", "rmse")
)

# iter runtime
log_config = dict(
    _delete_=True,
    interval=50,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        dict(type='TensorboardLoggerHook')
    ])


find_unused_parameters = True
