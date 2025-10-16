import cv2 
import numpy as np 
import imutils
import easyocr
import matplotlib
from matplotlib import pyplot as plt 

img = cv2.imread('images/car.jpg')

#Оптимизация (перевод в серый)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Находим углы
img_filter = cv2.bilateralFilter(gray, 11, 15, 15)
edges = cv2.Canny(img_filter, 30, 200)

#Контуры
conts = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
conts = imutils.grab_contours(conts)
conts = sorted(conts, key=cv2.contourArea, reverse=True)

pos = None  #Предполагаемая координата номера
for cont in conts:
    approx = cv2.approxPolyDP(cont, 10, True) # координаты похожие на прямоугольник закрытого типа
    
    if len(approx) == 4: # координаты прямоугоьника
        pos = approx
        break

# Поиск номера по маске
mask = np.zeros(gray.shape, dtype=np.uint8)
new_img = cv2.drawContours(mask, [pos], 0, 255, -1)
bitwise_img = cv2.bitwise_and(img, img, mask=mask)

# Поиск координат номера
(x, y) = np.where(mask==255)
(x1, y1) = (np.min(x), np.min(y))
(x2, y2) = (np.max(x), np.max(y))
crop = gray[x1:x2, y1:y2]

#Получение текста из номера машины
text = easyocr.Reader(['en'])
text = text.readtext(crop)

res = text[0][-2]
final_image = cv2.putText(img, res, (x1 - 200, y2 + 160), cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 255), 2)
final_image = cv2.rectangle(img, (x1, x2), (y1, y2), (0, 255, 0), 1)

plt.imshow(cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB))
plt.show()