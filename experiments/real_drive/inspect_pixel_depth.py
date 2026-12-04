import argparse
from pathlib import Path
import cv2


gto = None
gt = None
pdo = None
pd = None


def click_event(event, x, y, flags, params):

    global gt, pd

    if event == cv2.EVENT_LBUTTONDOWN:
        gt = gto.copy()
        pd = pdo.copy()
        gxy = gt[y, x]
        pxy = pd[y, x]
        cv2.circle(gt, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(gt, f"{gxy}", (x, y), 5, 1.0, 255, 1)
        cv2.circle(pd, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(pd, f"{pxy}", (x, y), 5, 1.0, 255, 1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Inspect depths at a selected pixel")
    parser.add_argument("data_path", type=Path, help="directory of input/depth/pred/demo JPEGs")
    parser.add_argument("frame", help="frame ID used in img_<ID>_*.jpg")
    args = parser.parse_args()
    data_path = args.data_path
    fid = args.frame

    gtf = data_path / f"img_{fid}_depth.jpg"
    gto = cv2.imread(str(gtf), -1)
    pdf = data_path / f"img_{fid}_pred.jpg"
    pdo = cv2.imread(str(pdf), -1)
    imf = data_path / f"img_{fid}_input.jpg"
    im = cv2.imread(str(imf), -1)
    dmf = data_path / f"img_{fid}_demo.jpg"
    demo = cv2.imread(str(dmf), -1)

    gt = gto.copy()
    pd = pdo.copy()
    # print(gt.shape)
    cv2.imshow('input', im)
    cv2.imshow('depth', demo)
    cv2.imshow('gt_depth', gt)
    cv2.setMouseCallback('gt_depth', click_event)

    while (1):
        cv2.imshow('gt_depth', gt)
        cv2.imshow('pred', pd)
        if cv2.waitKey(20) & 0xFF == 27:
            break
    cv2.destroyAllWindows()
