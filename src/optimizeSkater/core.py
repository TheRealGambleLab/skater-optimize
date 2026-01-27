import numpy as np
from numba import njit
from dataclasses import dataclass
from typing import Callable, Generator

@dataclass
class CovProperties:
	timepoints: np.ndarray # numpy array of timepoints
	cov:np.ndarray # numpy table of coverage by timepoint
	jct:np.ndarray # numpy array of junctions by timepoint
	timepoint_weight:np.ndarray # weight for each timepoint
	jct_weight:np.ndarray # weight for each junction
	gamma:np.ndarray # contamination multiplier

@dataclass
class EventProperties:
	v:np.ndarray # array of splicing/cleavage rates
	critNT:np.ndarray # critical nucleotides for event
	nt:list[np.ndarray] # nucleotides used in event
	basic_fun:tuple[Callable[[np.ndarray],np.ndarray],Callable[[np.ndarray],np.ndarray],Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray]]
	generator:list[Callable[[float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray],Generator[tuple[np.ndarray,np.ndarray],None,None]]]

@dataclass
class RssProperties:
	timepoints: np.ndarray
	eventParameters: list[EventProperties]
	covParameters: CovProperties
	beta:np.ndarray
	zero_minus: bool
	unreleased: bool
	likelihood: bool

@njit(cache = True)
def getTau(polRate:np.ndarray,times:np.ndarray,nts:np.ndarray) -> np.ndarray:
	output = np.zeros(len(nts),float)
	polRate_local = np.append(polRate,polRate[-1])
	speedZone = 0
	passed = 0
	elapsed = 0
	for i in range(len(nts)):
		flag = True
		while flag:
			if nts[i] < passed + polRate_local[speedZone]*(times[speedZone+1]-times[speedZone]):
				output[i] = elapsed + (nts[i]-passed)/polRate_local[speedZone]
				flag = False
			else:
				elapsed += times[speedZone+1]-times[speedZone]
				passed += polRate_local[speedZone]*(times[speedZone+1]-times[speedZone])
				speedZone += 1
	return output

def event(Gs:float,G:float,vn:np.ndarray,localV:np.ndarray,polRate:np.ndarray,timepoints:np.ndarray,mature:np.ndarray,critNT:np.ndarray,nt:list[np.ndarray],basicFun: tuple[Callable[[np.ndarray],np.ndarray],Callable[[np.ndarray],np.ndarray],Callable[[np.ndarray,np.ndarray,np.ndarray],np.ndarray]],generator:list[Callable[[float,float,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray],Generator[tuple[np.ndarray,np.ndarray],None,None]]]) -> tuple[list[np.ndarray],list[np.ndarray]]:
	# Calculate parameters
	critTau = getTau(polRate,timepoints,critNT)
	vi = basicFun[0](localV)
	delta = basicFun[1](critTau)
	dr = basicFun[2](localV,vi,critTau)

	# Calculate Score
	cov = [[] for _ in range(len(timepoints))]
	jct = [[] for _ in range(len(timepoints))]
	for i in range(len(generator)):
		tau = getTau(polRate,timepoints,nt[i])
		for x,j in zip(generator[i](Gs,G,vn,localV,critTau,tau,timepoints,delta,vi,dr,mature),range(len(timepoints))):
			# NOTE: the generator will return nan in case of an overflow
			cov[j].append(x[0])
			jct[j].append(x[1])
	outCov = [np.concatenate(x) for x in cov]
	outJct = [np.concatenate(x) for x in jct]
	return outCov,outJct


def gene(var:np.ndarray,timepoints:np.ndarray,eventParameters:list[EventProperties],mature:np.ndarray,beta:np.ndarray) -> tuple[np.ndarray,np.ndarray]:
	# Split up variables
	Gs = var[0]
	Gb = var[1]
	vn = var[2]
	polRate = var[-1*len(timepoints):-2]
	
	cov = []
	jct = []
	for x in eventParameters:
		localV = np.array([var[i+3] for i in x.v])
		y,z = event(Gs,Gb,vn,localV,polRate,timepoints,mature,x.critNT,x.nt,x.basic_fun,x.generator)
		cov.append(y)
		jct.append(z)
	outCov = np.concatenate(cov,1)/beta[:, np.newaxis]
	outJct = np.concatenate(jct,1)/beta[:, np.newaxis]
	return outCov,outJct


def rss(var:np.ndarray,timepoints:np.ndarray,eventParameters:list[EventProperties],covParameters:CovProperties,beta:np.ndarray,zero_minus:bool,unreleased:bool,likelihood:bool) -> float:
	cov = covParameters.cov
	jct = covParameters.jct
	timepoint_weight = covParameters.timepoint_weight
	jct_weight = covParameters.jct_weight
	
	gamma = covParameters.gamma
	alpha = 0.31

	if not unreleased: 
		mRNA = var[-1]
		nascent = 0
	else:
		mRNA = var[-1]
		nascent = var[-2]
		# NOTE SHOULD THIS BE USING TOTAL CLEAVAGE RATE INSTEAD OF ONLY THE FINAL ONE?
	con = (gamma-alpha)/(max(gamma)-alpha)*mRNA + nascent*np.exp(-var[-1*len(timepoints)-1]*timepoints)

	if zero_minus:
		contamination = con
		mature = 0*con
	else:
		contamination = 0*con
		mature = con
	
	zero_timepoint = cov[0]
	zero_jct = jct[0]

	modelCov,modelJct = gene(var,timepoints,eventParameters,mature,beta)
	score = float(0)
	epsilon = np.nextafter(np.float64(0),1)
	for i in range(len(timepoints)):
		if likelihood:
			p = modelCov[i]
			p[p==0] = epsilon
			score -= np.sum(cov[i]* np.log(p) - p)
			#NOTE NEED TO ADD FUNCTION TO CALCULATE AND ADD FIXED COMPONENT OF LIKELIHOOD
		else:
			score += timepoint_weight[i]*( np.sum((modelCov[i]-cov[i]+zero_timepoint*contamination[i])**2) + np.sum(jct_weight*(modelJct[i]-jct[i]+zero_jct*contamination[i])**2) ) 

	return score


def model(var:np.ndarray,timepoints:np.ndarray,eventParameters:list[EventProperties],covParameters:CovProperties,beta:np.ndarray,zero_minus:bool,unreleased:bool) -> tuple[np.ndarray,np.ndarray]:
	cov = covParameters.cov
	jct = covParameters.jct
	timepoint_weight = covParameters.timepoint_weight
	jct_weight = covParameters.jct_weight
	
	gamma = covParameters.gamma
	alpha = 0.31

	if not unreleased: 
		mRNA = var[-1]
		nascent = 0
	else:
		mRNA = var[-1]
		nascent = var[-2]
	con = (gamma-alpha)/(max(gamma)-alpha)*mRNA + nascent*np.exp(-var[-1*len(timepoints)-1]*timepoints)

	if zero_minus:
		contamination = con
		mature = 0*con
	else:
		contamination = 0*con
		mature = con
	
	zero_timepoint = cov[0]
	zero_jct = jct[0]

	modelCov,modelJct = gene(var,timepoints,eventParameters,mature,beta)

	if zero_minus:
		for i in range(len(timepoints)):
			modelCov[i] = modelCov[i]+zero_timepoint*contamination[i]
			modelJct[i] = modelJct[i] + zero_jct*contamination[i]

	nt = []
	for x in eventParameters: 
		nt.append(np.concatenate(x.nt))
	nt = np.concatenate(nt)
	idx = np.argsort(nt)
	return modelCov[:,idx] , np.transpose(modelJct)