#ifndef NEURON_H
#define NEURON_H

#include "include.h"

struct neuron {
	int id; //Not necessarily sequential. For debugging only.
	size_t num_inputs;
	size_t num_outputs;
	struct neuron **inputs;
	struct neuron **outputs;
	double *weights; //Weights on the inputs
	double *errors; //Calculated errors on the inputs
	double node_delta;
	double output;
	double bias, bias_int_error, bias_output, bias_weight, bias_error;
};

void init_neuron (struct neuron *n);
void free_neuron (struct neuron *n);
void f_prop_neuron (struct neuron *n, double (*activation)(double));
void b_prop_neuron (struct neuron *n, double (*derivative)(double));
void b_prop_out_neuron (struct neuron *n, double target, double (*derivative)(double));
void adjust_neuron (struct neuron *n, double learning_rate);

#endif
