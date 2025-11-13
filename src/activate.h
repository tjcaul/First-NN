#ifndef ACTIVATE_H
#define ACTIVATE_H

#include "include.h"

struct function_pair {
	char* name;
	char letter;
	double (*activation)(double);
	double (*derivative)(double);
};

struct function_pair *pick_activation (char c);

#endif
