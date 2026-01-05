# Presented by KeJi
# Date: 2026-01-05
# Vision Mamba CPU Makefile (GGML with Selective Scan)

CC = gcc
CFLAGS = -Wall -Wextra -O2 -std=c99
LDFLAGS = -lm -lpthread

# GGML库路径
GGML_DIR = ../ggml
GGML_INCLUDE = $(GGML_DIR)/include
GGML_BUILD = $(GGML_DIR)/build/src

# 包含路径
INCLUDES = -I$(GGML_INCLUDE)

# 链接库
LIBS = -L$(GGML_BUILD) \
       -Wl,-rpath,$(GGML_BUILD) \
       -lggml -lggml-base -lggml-cpu

# 源文件
SRC_DIR = Src
SRC_FILES = $(SRC_DIR)/vision_mamba.c $(SRC_DIR)/selective_scan.c
TEST_FILE = test.c
OUTPUT_FILE = vision_mamba_output.c

# 目标文件
BUILD_DIR = build
OBJ_FILES = $(BUILD_DIR)/vision_mamba.o $(BUILD_DIR)/selective_scan.o
TEST_OBJ = $(BUILD_DIR)/test.o
OUTPUT_OBJ = $(BUILD_DIR)/vision_mamba_output.o

# 可执行文件
TARGET = test_vision_mamba
OUTPUT_TARGET = vision_mamba_output

.PHONY: all clean run output

all: $(BUILD_DIR) $(TARGET) $(OUTPUT_TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/vision_mamba.o: $(SRC_DIR)/vision_mamba.c $(SRC_DIR)/vision_mamba.h $(SRC_DIR)/selective_scan.h
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/selective_scan.o: $(SRC_DIR)/selective_scan.c $(SRC_DIR)/selective_scan.h
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/test.o: $(TEST_FILE) $(SRC_DIR)/vision_mamba.h $(SRC_DIR)/selective_scan.h
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/vision_mamba_output.o: $(OUTPUT_FILE) $(SRC_DIR)/vision_mamba.h $(SRC_DIR)/selective_scan.h
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(TARGET): $(OBJ_FILES) $(TEST_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LIBS) $(LDFLAGS)

$(OUTPUT_TARGET): $(OBJ_FILES) $(OUTPUT_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LIBS) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

output: $(OUTPUT_TARGET)
	./$(OUTPUT_TARGET)

clean:
	rm -rf $(BUILD_DIR) $(TARGET) $(OUTPUT_TARGET)
