#include <Wire.h>
#include <Arduino.h>
#include <Arduino_FreeRtos.h>
#include <Adafruit_PWMServoDriver.h>

#pragma once

void serial_receive(void *pvParameters);
void serial_transmit(void *pvParameters);

void arm_interrupt(void *pvParameters);
void arm_interrupt_handler(void *pvParameters);

void rotate(void *pvParameters);
void base(void *pvParameters);
void bend(void *pvParameters);
void grab(void *pvParameters);