"""Export forward_dummy for a fixed-size, normalized NCHW RGB tensor."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--size', nargs=2, type=int, metavar=('HEIGHT', 'WIDTH'),
                        help='input size (defaults to the Real Drive config imsize)')
    parser.add_argument('--device', default='cpu',
                        help='CPU avoids the CUDA deformable-attention export limitation')
    args = parser.parse_args()

    import torch
    from depth.apis import init_depther

    model = init_depther(args.config, args.checkpoint, args.device)
    size = args.size or (model.cfg.imsize, model.cfg.imsize)
    if min(size) < 1:
        parser.error('input dimensions must be positive')

    class TraceDepth(torch.nn.Module):
        def __init__(self, depther):
            super().__init__()
            self.depther = depther

        def forward(self, image):
            return self.depther.forward_dummy(image)

    example = torch.zeros(1, 3, *size, device=args.device)
    with torch.no_grad():
        traced = torch.jit.trace(TraceDepth(model).eval(), example)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(args.output))
    print(f'Saved {args.output} for input shape {tuple(example.shape)}')


if __name__ == '__main__':
    main()
