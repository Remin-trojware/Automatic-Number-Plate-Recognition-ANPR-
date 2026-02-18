import cv2
import ctypes

def center_window(win_name, img):
    h,w=img.shape[:2]
    
    screen_w=1366
    screen_h=768

    x=(screen_w-w)//2
    y=(screen_h-h)//2

    cv2.moveWindow(win_name,x,y)

img=cv2.imread("Img/deccanherald_import_sites_dh_files_article_images_2012_08_09_270431.jpg")
cv2.namedWindow('Car Img',cv2.WINDOW_NORMAL)
cv2.imshow('Car Img', img)
center_window('Car Img',img)
cv2.waitKey(0)
cv2.destroyAllWindows()

gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray=cv2.bilateralFilter(gray,11,17,17)

cv2.namedWindow('Gray Img',cv2.WINDOW_NORMAL)
cv2.imshow('Gray Img', img)
center_window('Gray Img',img)
cv2.waitKey(0)
cv2.destroyAllWindows()

edged=cv2.Canny(gray,30,200)

cv2.imshow('Edges', edged)
cv2.waitKey(0)
cv2.destroyAllWindows()

contours,_ =cv2.findContours(
    edged, cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE
)
contours=sorted(contours, key=cv2.contourArea,reverse=True)

plate_cnt=None

for c in contours:
    peri=cv2.arcLength(c,True)
    approx=cv2.approxPolyDP(c,0.018*peri, True)
    if len(approx)==4:
        plate_cnt=approx
        break

x,y,w,h=cv2.boundingRect(plate_cnt)
plate_img=gray[y:y+h,x:x+w]

cv2.namedWindow('Num plt',cv2.WINDOW_NORMAL)
cv2.imshow('Num plt', plate_img)
center_window('Num plt',plate_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
