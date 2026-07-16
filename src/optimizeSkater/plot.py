import numpy as np
import matplotlib
matplotlib.use('Agg')  # Select the non-interactive backend before pyplot loads.
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import cycle
from dataclasses import dataclass

from formats import SkaterData

from .optimize import ParameterEvolution

@dataclass
class SegmentWeight:
	start:int
	stop:int
	weight:str

def get_weight_intervals(introns:list[tuple[int,int]],txend:np.ndarray|list[int]) -> list[SegmentWeight]:
	# Get list of all intervals:
	point_coord = [0] # Coordinate
	point_opens = [ [] ] # Alternatively included intervals starts
	point_closes = [ [] ] # Alternatively inclued interval ends
	
	# Sort introns
	local_introns = [(i[0],i[1],j) for j,i in enumerate(introns)]

	for x in local_introns:
		# First handle 5' end of the intron
		if x[0] in point_coord:
			point_opens[point_coord.index(x[0])].append(x[2])
		else:
			point_coord.append(x[0])
			point_opens.append([x[2]])
			point_closes.append([])
		# Then handle 3' end
		if x[1] in point_coord:
			point_closes[point_coord.index(x[1])].append(x[2])
		else:
			point_coord.append(x[1])
			point_opens.append([])
			point_closes.append([x[2]])
	for i in range(len(txend)):
		point_coord.append(txend[i])
		point_opens.append([len(introns)+i])
		point_closes.append([])
		
	# Sort
	idx = np.argsort(point_coord)
	point_coord = [point_coord[i] for i in idx]
	point_opens = [point_opens[i] for i in idx]
	point_closes = [point_closes[i] for i in idx]

	# Find intervals:
	intervals_intronic = []
	intervals_alternative = []
	intervals_exonic = []
	open_intervals = []
	for i in range(len(point_coord)-1):
		# Update intervals:
		for k in point_opens[i]: open_intervals.append(k)
		for k in point_closes[i]: open_intervals.remove(k)

		# Check if interval is intronic:
		if any(x in point_opens[i] for x in point_closes[i+1]):
			intervals_intronic.append(SegmentWeight(point_coord[i],point_coord[i+1],'I'))
		elif len(open_intervals) > 0:
			intervals_alternative.append(SegmentWeight(point_coord[i],point_coord[i+1],'A'))
		else:
			intervals_exonic.append(SegmentWeight(point_coord[i],point_coord[i+1],'C'))
	
	# Reorder to make plots nicer:
	output = intervals_intronic+intervals_alternative+intervals_exonic
	return output

def _color_generator():
	# Define a list of colors you want to cycle through
	colors = ['black', 'red', 'green', 'blue', 'orange', 'purple']
		
	# Create an infinite loop over the list of colors
	color_cycle = cycle(colors)

	# Yield colors one by one from the cycle
	while True:
		yield next(color_cycle)

def combinedPlot(gene:SkaterData,savename:Path,timepoints:np.ndarray|list[float],model:dict[str,np.ndarray]={},spacing:int=200,gene_label:bool=True,label_introns:bool=False,scale_y_axis:bool=False,height:float=0.5) -> None:
	# Parameters
	coverage = np.asarray(gene.cov)
	num_timepoints = len(timepoints)
	if coverage.ndim != 2 or coverage.shape[0] < num_timepoints:
		raise ValueError('gene.cov must contain one coverage vector per timepoint')
	if spacing < 1:
		raise ValueError('spacing must be a positive integer')
	if height <= 0:
		raise ValueError('height must be positive')

	nt = np.arange(0,coverage.shape[1],spacing)
	model_nt = np.arange(coverage.shape[1])
	# Aggregate each fixed-width sampling interval rather than selecting one nt.
	data = {}
	for i in range(num_timepoints):
		data[i] = np.array([
			np.nanmean(coverage[i,start:min(start+spacing,coverage.shape[1])])
			for start in nt
		])

	# Each timepoint receives the TT coverage figure height; the bottom gene
	# schematic is compressed to one quarter of a coverage panel.
	n_rows = num_timepoints+int(gene_label)
	height_ratios = [1]*num_timepoints+([0.25] if gene_label else [])
	fig_height = height*(num_timepoints+(0.25 if gene_label else 0))
	fig, axs = plt.subplots(n_rows,1,sharex=True,figsize=(8,fig_height),
		gridspec_kw={'height_ratios':height_ratios})
	axs = np.atleast_1d(axs)
	# Calculate the common y-axis limits
	finite_data = coverage[:num_timepoints][np.isfinite(coverage[:num_timepoints])]
	if finite_data.size == 0:
		raise ValueError('gene.cov contains no finite coverage values')
	global_min = np.min(finite_data)
	global_max = np.max(finite_data)
	model_colors = ['black'] + plt.rcParams['axes.prop_cycle'].by_key().get('color',[])
	for i in range(num_timepoints):
		axs[i].bar(nt, data[i], width=spacing, align='edge', label='data', zorder=1)
		axs[i].set_ylabel(str(timepoints[i]))
		if scale_y_axis: axs[i].set_ylim(global_min, global_max)  # Set the same y-axis limits for all subplots

		# Match tt-skater coverage axes: retain the left and bottom spines.
		axs[i].spines['top'].set_visible(False)
		axs[i].spines['right'].set_visible(False)
		axs[i].tick_params(axis='both', which='both', length=0)
		axs[i].tick_params(axis='y', labelleft=False)

		for model_idx,(k,m) in enumerate(model.items()):
			model_values = np.asarray(m)
			if model_values.ndim != 2 or model_values.shape != coverage.shape:
				raise ValueError(f'model {k!r} must have shape {coverage.shape}')
			axs[i].plot(model_nt,model_values[i],label=k,linewidth=1.5,
				color=model_colors[model_idx % len(model_colors)],zorder=2)
	if gene_label:
		# Add genome label
		introns = [i for i in gene.introns.keys()]
		introns.sort(key=lambda x: (x[1], x[0]))
		exon_weight_intervals = get_weight_intervals(introns,gene.cps)
		
		for x in exon_weight_intervals:
			if x.weight == 'I':
				axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=1,color='black')
			elif x.weight == 'A':
				axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=2,color='grey')
			elif x.weight == 'C':
				axs[-1].plot(np.arange(start=x.start,stop=x.stop),np.zeros(x.stop-x.start),linewidth=4,color='silver')
		# Find cleavage sites
		for x in gene.cps:
			axs[-1].plot([x],[0],'r|')
		y_min = -1
		if label_introns:
			# Show splice-sites
			for j in range(len(introns)):
				axs[-1].plot(np.arange(start=introns[j][0],stop=introns[j][1]),(-2*j-2)*np.ones(introns[j][1]-introns[j][0]),color='darkgoldenrod')
			y_min = -2*j-3
		axs[-1].set_ylim(y_min,1)

		# Remove spines and ticks
		axs[-1].spines['top'].set_visible(False)
		axs[-1].spines['right'].set_visible(False)
		#axs[-1].spines['bottom'].set_visible(False)
		axs[-1].spines['left'].set_visible(False)
		axs[-1].tick_params(axis='y', which='both', length=0)
		axs[-1].get_yaxis().set_visible(False)

	# Label the shared genomic-distance axis below the schematic track.
	axs[-1].set_xlabel("Distance from TSS")

	if model:
		axs[0].legend()

	# Match the TT coverage plot margins and vertical track spacing.
	fig.subplots_adjust(left=0.07,right=0.98,top=0.95,bottom=0.1,hspace=0.2)

	# Show the plots
	plt.savefig(savename,dpi=400)
	plt.close()

def junctionalPlot(gene:SkaterData,savename:Path,timepoints:np.ndarray|list[float],model:dict[str,dict[tuple[int,int],tuple[np.ndarray,list[np.ndarray]]]]={},n_rows:int=3,junction_bin_size:int=10):
	if junction_bin_size < 1:
		raise ValueError('junction_bin_size must be a positive integer')
	introns = [i for i in gene.introns.keys()]
	introns.sort(key=lambda x: (x[1], x[0]))
	num_plots = len(timepoints)
	num_rows = n_rows
	num_cols = (num_plots + num_rows - 1) // num_rows

	# Calculate the figure size based on the number of columns
	fig_width = 4 * num_cols
	fig_height = 10

	for n_plot, (i, values) in enumerate(gene.introns.items()):
	
		local_savename = savename.parent / f'{savename.stem}_{n_plot}{savename.suffix}'
		fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(fig_width, fig_height))
		axes = np.asarray(axes)
		if axes.ndim == 1:
			axes = axes.reshape(num_rows, num_cols)

		for t in range(len(timepoints)):
			# Get plot number
			row = t // num_cols
			col = t % num_cols
			ax = axes[row,col]

			# Get positions and splicing status
			pos = values[t][0]
			status = values[t][1]

			# Gather reads by position
			grouped_pos = np.unique(pos)
			counts = np.zeros(len(grouped_pos))
			spliced = np.zeros(len(grouped_pos))
			for p,s in zip(pos,status):
				idx = np.searchsorted(grouped_pos,p)
				counts[idx] += 1
				spliced[idx] += s
			
			# Create plots
			ax.scatter(grouped_pos,spliced/counts,counts**0.5)

			# Average junction values in fixed-width nucleotide bins and draw
			# the binned averages as a line over the individual observations.
			bin_start = (pos // junction_bin_size) * junction_bin_size
			grouped_bins = np.unique(bin_start)
			bin_average = np.array([
				np.mean(status[bin_start == b]) for b in grouped_bins
			])
			ax.plot(grouped_bins + junction_bin_size / 2, bin_average,
				color='black', linewidth=1.2, label=f'{junction_bin_size}-nt average')

			ax.set_title(f'Intron ({i[0]},{i[1]}) at {timepoints[t]} min')
			ax.set_xlabel('Distance from TSS')
			ax.set_ylabel('Fractional Splicing Status')

			# Add modeled plots
			for m,x in model.items():
				p = x[i][0]
				s = x[i][1][t]
				ax.plot(p,s,label=m)
			if model:
				ax.legend()

		# Remove any empty subplots
		for j in range(num_plots, num_rows * num_cols):
			row = j // num_cols
			col = j % num_cols
			fig.delaxes(axes[row, col])# type: ignore

		plt.tight_layout()
		plt.savefig(local_savename,dpi=400)
		plt.close()

def evolutionPlot(param:ParameterEvolution,path:Path,name:str) -> None:
	# Assume path is a pathlib Path.
	param.concat()
	# Plot G, vn, vb
	plt.figure()
	plt.plot(param.gen,param.Gs,'.',label='Gs',markersize=1,markeredgecolor='none')
	plt.plot(param.gen,param.Gb,'.',label='Gb',markersize=1,markeredgecolor='none')
	plt.plot(param.gen,param.vn,'.',label='vn',markersize=1,markeredgecolor='none')
	plt.plot(param.gen,param.vb,'.',label='vb',markersize=1,markeredgecolor='none')
	plt.yscale('log')
	plt.xlabel('generation')
	plt.ylabel('Spawn and G')
	plt.legend()
	plt.title(name+' init')
	plt.savefig(path / f'{name}_init.png',dpi=100)
	plt.close()

	# Plot v
	n_v = len(param.v[0])
	counter = -1
	for i in range(n_v):
		if i % 4 == 0:
			if counter >= 0:
				plt.yscale('log')
				plt.legend()
				plt.savefig(path / f'{name}_lambda_{counter}.png',dpi=100)
				plt.close()
			counter += 1
			plt.figure()
			plt.xlabel('generation')
			plt.ylabel('lambda')
			plt.title(f'{name} lambda {counter}')
		if type(param.v) == np.ndarray:
			plt.plot(param.gen,param.v[:,i],'.',label=f'v{i}',markersize=1,markeredgecolor='none')
		else: raise Exception('param.v is not np.ndarray')
	plt.yscale('log')
	plt.legend()
	plt.savefig(path / f'{name}_lambda_{counter}.png',dpi=100)
	plt.close()

	# Plot pol II
	n_pol = len(param.pol[0])
	counter = -1
	for i in range(n_pol):
		if i % 4 == 0:
			if counter >= 0:
				plt.legend()
				plt.savefig(path / f'{name}_PolII_{counter}.png',dpi=100)
				plt.close()
			counter += 1
			plt.figure()
			plt.xlabel('generation')
			plt.ylabel('nt/min')
			plt.title(f'{name} Elongation Rate {counter}')
		if type(param.pol) == np.ndarray:
			plt.plot(param.gen,param.pol[:,i],'.',label=f'ER{i}',markersize=1,markeredgecolor='none')
		else: raise Exception('param.pol is not np.ndarray')
	plt.legend()
	plt.savefig(path / f'{name}_PolII_{counter}.png',dpi=100)
	plt.close()
	
	# Plot contamination
	plt.figure()
	plt.plot(param.gen,param.c,'.',label='C',markersize=1,markeredgecolor='none')
	#plt.plot(param.gen,param.k,'.',label='K',markersize=1)
	plt.yscale('log')
	plt.xlabel('generation')
	plt.ylabel('Contamination')
	plt.legend()
	plt.title(name+' contamination')
	plt.savefig(path / f'{name}_contamination.png',dpi=100)
	plt.close()

	# Plot RSS scores
	plt.figure()
	plt.ylim(min(param.scores)-1,min(param.scores[param.gen == 0]+1))
	plt.plot(param.gen,param.scores,'.',markersize=1,markeredgecolor='none')
	plt.xlabel('generation')
	plt.ylabel('RSS')
	plt.yscale('log')
	plt.title(name+' RSS')
	plt.savefig(path / f'{name}_rss.png',dpi=100)
	plt.close()
