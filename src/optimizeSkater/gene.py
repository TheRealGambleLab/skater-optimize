import numpy as np

from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass

from formats import Gene

from .core import model
from .initialize import initialize_tuple, getCoverage

@dataclass 
class Model:
	param: np.ndarray
	cov: np.ndarray
	jct: dict

def modelCoverage(gene:Gene,beta:np.ndarray,gamma:np.ndarray,parameters:np.ndarray,function_dir:Path,zero_minus:bool=False, unreleased:bool=True):
	# NOTE: Modeled coverage is noramlized by beta. Raw coverage (saved in self.cov and self.jct) is not.
	parameters = deepcopy(parameters)

	#si.initialize_modules(self)
	checkNT = np.array([True]*len(gene.cov[0]))
	eventParameters = initialize_tuple(gene,checkNT,function_dir,ntstep=1,downstream = (gene.bonus != 0))
	temp = []
	for i in eventParameters:
		for j in i.nt:
			for n in j:
				temp.append(n)
	#temp.sort()
	covParameters = getCoverage(gene,beta,gamma,np.array(temp))

	keys = [event.jct2coord[x] for event in gene.events for interval in event.usedIntervals for x in event.int2jct[interval]]

	a,b = model(parameters,gene.time,eventParameters,covParameters,beta,zero_minus = zero_minus,unreleased=unreleased)
	jct = {}
	for x,y in zip(b,keys):
		jct[y] = x
	return Model(parameters,a,jct)

def shiftCoverage(gene:Gene,model:Model):
	gene.cov = model.cov
	gene.jct = model.jct
