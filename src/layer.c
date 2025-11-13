#include "include.h"
#include "layer.h"

void init_layer (struct layer *l, size_t input_sz, size_t output_sz) {
	l->neurons = malloc(sizeof(l->neurons[0]) * l->num_neurons);
	for (size_t i = 0; i < l->num_neurons; ++i) {
		l->neurons[i] = malloc(sizeof(*(l->neurons[0])));
		l->neurons[i]->num_inputs = input_sz;
		l->neurons[i]->num_outputs = output_sz;
		init_neuron(l->neurons[i]);
	}
}

void free_layer (struct layer *l) {
	for (size_t i = 0; i < l->num_neurons; ++i)
		free_neuron(l->neurons[i]);
	free(l->neurons);
}

int link_layers (const struct layer *a, struct layer *b) {
	for (size_t ai = 0; ai < a->num_neurons; ++ai)
		for (size_t bi = 0; bi < b->num_neurons; ++bi) {
			struct neuron *an = a->neurons[ai];
			struct neuron *bn = b->neurons[bi];
			an->outputs[bi] = bn;
			bn->inputs[ai] = an;
		}
	return 0;
}

void f_prop_layer (const struct layer *l) {
	for (size_t i = 0; i < l->num_neurons; ++i)
		f_prop_neuron(l->neurons[i], l->functions->activation);
}

void b_prop_layer (const struct layer *l) {
	for (size_t i = 0; i < l->num_neurons; ++i)
		b_prop_neuron(l->neurons[i], l->functions->derivative);
}

void b_prop_out_layer (const struct layer *l, const double *expected) {
	for (size_t i = 0; i < l->num_neurons; ++i)
		b_prop_out_neuron(l->neurons[i], expected[i], l->functions->derivative);
}

void adjust_layer (const struct layer *l, double learning_rate) {
	for (size_t i = 0; i < l->num_neurons; ++i)
		adjust_neuron(l->neurons[i], learning_rate);
}
