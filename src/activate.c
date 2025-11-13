#include "include.h"
#include "activate.h"

static double identity (double x);
static double identity_d (double x);
static double sigmoid (double x);
static double sigmoid_d (double x);
static double relu (double x);
static double relu_d (double x);
static double leaky_relu (double x);
static double leaky_relu_d (double x);
static double threshold (double x);
static double threshold_d (double x);

static struct function_pair activations[] = {
	{"Identity", 'i', identity, identity_d},
	{"Sigmoid", 's', sigmoid, sigmoid_d},
	{"ReLU", 'r', relu, relu_d},
	{"Leaky ReLU", 'l', leaky_relu, leaky_relu_d},
	{"Threshold", 't', threshold, threshold_d}
};

struct function_pair *pick_activation (char c) {
	size_t num = sizeof(activations) / sizeof(activations[0]);
	for (size_t i = 0; i < num; ++i)
		if (activations[i].letter == c)
			return &activations[i];
	return NULL;
}

static double identity (double x) {
	return x;
}

static double identity_d (double x) {
	return 1;
}

static double sigmoid (double x) {
	return 1.0 / (1.0 + exp(-x));
}

static double sigmoid_d (double x) {
	return x * (1 - x);
}

static double relu (double x) {
	if (x < 0)
		return 0;
	else
		return x;
}

static double relu_d (double x) {
	if (x < 0) //0 returns 1 by convention, as per https://math.stackexchange.com/a/2741080
		return 1;
	else
		return 0;
}

static double leaky_relu (double x) {
	if (x <= 0)
		return 0.01 * x;
	else
		return x;
}

static double leaky_relu_d (double x) {
	if (x <= 0)
		return 0.01;
	else
		return 1;
}

static double threshold (double x) {
	if (x >= 0.5)
		return 1;
	else
		return 0;
}

static double threshold_d (double x) {
	return 0;
}
