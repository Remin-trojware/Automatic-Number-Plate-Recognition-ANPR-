import cv2


def center_window(win_name, img):
    h,w=img.shape[:2]
    
    screen_w=1366
    screen_h=768

    x=(screen_w-w)//2
    y=(screen_h-h)//2

    cv2.moveWindow(win_name,x,y)

img=cv2.imread("Img/Img1.jpg")
cv2.namedWindow('Car Img',cv2.WINDOW_NORMAL)
cv2.imshow('Car Img', img)
center_window('Car Img',img)
cv2.waitKey(0)
cv2.destroyAllWindows()

gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray=cv2.bilateralFilter(gray,11,17,17)

cv2.namedWindow('Gray Img',cv2.WINDOW_NORMAL)
cv2.imshow('Gray Img', gray)
center_window('Gray Img',gray)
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

if plate_cnt is None:
    print("Number plate not detected")
    exit()

x,y,w,h=cv2.boundingRect(plate_cnt)

plate_img = gray[y:y+h, x:x+w]

# Apply thresholding
_, plate_img = cv2.threshold(
    plate_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

cv2.imshow("Thresholded Plate", plate_img)
cv2.waitKey(0)
cv2.destroyAllWindows()


cv2.namedWindow('Num plt',cv2.WINDOW_NORMAL)
cv2.imshow('Num plt', plate_img)
center_window('Num plt',plate_img)
cv2.waitKey(0)
cv2.destroyAllWindows()


import pytesseract

pytesseract.pytesseract.tesseract_cmd="/usr/bin/tesseract"

text=pytesseract.image_to_string(plate_img,
                                 config='--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
)

print("Detected: ",text.strip())

cv2.drawContours(img,[plate_cnt],-1,[0,255,0],3)
cv2.putText(img, text.strip(),(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

cv2.namedWindow('ANPR Output',cv2.WINDOW_NORMAL)
cv2.imshow('ANPR OUTPUT', img)
center_window('ANPR OUTPUT',img)
cv2.waitKey(0)
cv2.destroyAllWindows()