#ifndef LAYER_H
#define LAYER_H

#include "include.h"
#include "neuron.h"
#include "activate.h"

struct layer {
	size_t num_neurons;
	struct neuron **neurons;
	struct function_pair *functions;
};

void init_layer (struct layer *l, size_t input_sz, size_t output_sz);
void free_layer (struct layer *l);
int link_layers (const struct layer *a, struct layer *b);
void f_prop_layer (const struct layer *l);
void b_prop_layer (const struct layer *l);
void b_prop_out_layer (const struct layer *l, const double *expected);
void adjust_layer (const struct layer *l, double learning_rate);

#endif
