#include "include.h"
#include "neuron.h"

static void b_prop_bias (struct neuron *n, double (*derivative)(double));
static void get_node_delta (struct neuron *n, double (*derivative)(double));
static void get_node_delta_out (struct neuron *n, double target, double (*derivative)(double));
static int get_my_id (struct neuron *a, struct neuron *b);
static int gen_id (void);

void init_neuron (struct neuron *n) {
	n->id = gen_id();
	n->inputs = malloc(sizeof(n->inputs[0]) * n->num_inputs);
	n->outputs = malloc(sizeof(n->outputs[0]) * n->num_outputs);
	n->weights = malloc(sizeof(n->weights[0]) * n->num_inputs);
	n->errors = malloc(sizeof(n->errors[0]) * n->num_inputs);
	for (int i = 0; i < n->num_inputs; ++i) {
		n->inputs[i] = NULL;
		n->weights[i] = 0.5 + ((float)rand() / (float)RAND_MAX);
	}
	n->bias = 1.0;
	for (int i = 0; i < n->num_outputs; ++i)
		n->outputs[i] = NULL;
}

void free_neuron (struct neuron *n) {
	if (n->inputs != NULL)
		free(n->inputs);
	if (n->outputs != NULL)
		free(n->outputs);
	if (n->weights != NULL)
		free(n->weights);
	if (n->errors != NULL)
		free(n->errors);
}

void f_prop_neuron (struct neuron *n, double (*activation)(double)) {
	double sum = 0;
	for (size_t i = 0; i < n->num_inputs; ++i)
		sum += n->inputs[i]->output * n->weights[i];
	n->bias_output = activation(n->bias);
	sum += n->bias_output * n->bias_weight;
	const double average = sum / (n->num_inputs + 1); //+1 for bias
	n->output = activation(average);
}

void b_prop_neuron (struct neuron *n, double (*derivative)(double)) {
	get_node_delta(n, derivative);
	for (size_t i = 0; i < n->num_inputs; ++i) {
		n->errors[i] = n->node_delta * n->inputs[i]->output;
	}
	b_prop_bias(n, derivative);
}

void b_prop_out_neuron (struct neuron *n, double target, double (*derivative)(double)) {
	get_node_delta_out(n, target, derivative);
	for (size_t i = 0; i < n->num_inputs; ++i) {
		n->errors[i] = n->node_delta * n->inputs[i]->output;
	}
	b_prop_bias(n, derivative);
}

static void b_prop_bias (struct neuron *n, double (*derivative)(double)) {
	n->bias_error = n->node_delta * n->bias_output;
	double bias_node_delta = n->node_delta * n->bias_weight * derivative(n->bias_output);;
	n->bias_int_error = bias_node_delta * n->bias_output;
}

void adjust_neuron (struct neuron *n, double learning_rate) {
	for (size_t i = 0; i < n->num_inputs; ++i)
		n->weights[i] -= learning_rate * n->errors[i];
	n->bias_weight -= learning_rate * n->bias_error;
	n->bias -= learning_rate * n->bias_int_error;
}

static void get_node_delta (struct neuron *n, double (*derivative)(double)) {
	double sum = 0.0;
	for (int i = 0; i < n->num_outputs; ++i) {
		const double my_weight = n->outputs[i]->weights[get_my_id(n, n->outputs[i])];
		sum += n->outputs[i]->node_delta * my_weight;
	}
	n->node_delta = sum * derivative(n->output);
}

static void get_node_delta_out (struct neuron *n, double target, double (*derivative)(double)) {
	n->node_delta = (n->output - target) * derivative(n->output);
}

static int get_my_id (struct neuron *a, struct neuron *b) {
	for (int i = 0; i < b->num_inputs; ++i)
		if (b->inputs[i] == a)
			return i;
	fprintf(stderr, "Neuron #%i could not find itself in #%i's inputs. Unrecoverable.\n", a->id, b->id);
	exit(EXIT_FAILURE);
}
		
static int gen_id (void) {
	static int id = 0;
	return id++;
}
