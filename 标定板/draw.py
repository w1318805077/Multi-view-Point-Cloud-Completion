import cv2
import numpy as np

# ======================== 标定板参数（与原图完全一致）========================
squares_x = 11  # 棋盘格列数（水平方向）
squares_y = 8   # 棋盘格行数（垂直方向）
square_length_mm = 15  # 单个棋盘格边长 15mm
marker_length_mm = 12  # ArUco标记边长 12mm
dictionary_id = cv2.aruco.DICT_5X5_250  # 使用5x5的字典（250个唯一标记）

# 输出图像参数（DPI=300，适合打印）
dpi = 300
mm_to_inch = 25.4
margin_mm = 20  # 图像四周留白 20mm

# ======================== 计算图像尺寸 ========================
# 标定板实际物理尺寸
board_width_mm = squares_x * square_length_mm
board_height_mm = squares_y * square_length_mm

# 总图像尺寸（含留白）
total_width_mm = board_width_mm + 2 * margin_mm
total_height_mm = board_height_mm + 2 * margin_mm

# 转换为像素（300 DPI）
total_width_px = int(total_width_mm / mm_to_inch * dpi)
total_height_px = int(total_height_mm / mm_to_inch * dpi)

# 标定板在图像中的像素尺寸
board_width_px = int(board_width_mm / mm_to_inch * dpi)
board_height_px = int(board_height_mm / mm_to_inch * dpi)

# 计算标定板左上角偏移量（居中）
offset_x = (total_width_px - board_width_px) // 2
offset_y = (total_height_px - board_height_px) // 2

# ======================== 生成ChArUco标定板 ========================
# 创建ArUco字典
aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_id)

# 创建ChArUco板对象
board = cv2.aruco.CharucoBoard(
    (squares_x, squares_y),
    square_length_mm / 1000,  # OpenCV需要米为单位
    marker_length_mm / 1000,
    aruco_dict
)

# 生成标定板图像
board_img = board.generateImage(
    (board_width_px, board_height_px),
    marginSize=0,  # 我们自己控制留白
    borderBits=1
)

# 创建白色背景画布
full_img = np.ones((total_height_px, total_width_px), dtype=np.uint8) * 255

# 将标定板粘贴到画布中央
full_img[offset_y:offset_y+board_height_px, offset_x:offset_x+board_width_px] = board_img

# ======================== 添加底部文字说明（与原图一致）========================
text = f"www.calib.io | {squares_y}x{squares_x} | Checker Size: {square_length_mm} mm | Marker Size: {marker_length_mm} mm | Dictionary: AruCo DICT_5X5"
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.6
font_thickness = 1
text_color = 0  # 黑色

# 计算文字位置（底部居中，距离底部10mm）
text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
text_x = (total_width_px - text_size[0]) // 2
text_y = total_height_px - int(10 / mm_to_inch * dpi)

cv2.putText(full_img, text, (text_x, text_y), font, font_scale, text_color, font_thickness)

# ======================== 保存和显示 ========================
cv2.imwrite("charuco_board_8x11.png", full_img)
print(f"ChArUco标定板已生成并保存为 charuco_board_8x11.png")
print(f"物理尺寸：{board_width_mm:.1f}mm × {board_height_mm:.1f}mm（不含留白）")
print(f"图像尺寸：{total_width_px}px × {total_height_px}px @ 300 DPI")

# 显示图像（可选）
cv2.imshow("ChArUco Board", full_img)
cv2.waitKey(0)
cv2.destroyAllWindows()