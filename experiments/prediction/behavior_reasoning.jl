### A Pluto.jl notebook ###
# v0.19.4

using Markdown
using InteractiveUtils

# ╔═╡ 70db7f44-8bba-4cc6-9d03-60b85319f1bd
using Pkg; Pkg.activate("../../dev")

# ╔═╡ e5f85fff-47f6-405b-9d4a-edd3200c2d5a
using BSON

# ╔═╡ 488787ff-4f7f-42b5-8462-11e36a473ce6
using Random

# ╔═╡ 9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
using LinearAlgebra

# ╔═╡ 38cc281c-124a-44b6-b2da-007f050e60c2
using SerotoninNetworks

# ╔═╡ 7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
using CairoMakie

# ╔═╡ 713c4727-64bb-4ee4-b94c-6d718aec6f46
using Clustering

# ╔═╡ 385f5b84-cd21-435b-af9c-33676d4b5f70
import StatsBase

# ╔═╡ 13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
stats = StatsBase

# ╔═╡ 1d5f6399-15a4-42ef-9207-1f8cab07290b
module tools include("./utils.jl") end

# ╔═╡ 3cc2994e-f759-4d12-a6be-2f7916a1b9ee
md"""
# Analiyze K and Lambda 

We factor behavioral data in order to chose the optimal K and Lambda for generalization.
"""

# ╔═╡ a8a59aa4-a0a4-4745-93ec-9036ed1ab7c5
md"""
## Errors For Change in K
"""

# ╔═╡ 4452efc3-c911-481a-b2cc-1a48a2c3f668
#create the spaced values for the X = K axis
function makeK()
	kVals = []
	for k in 4:2:18
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end

	for k3 in 320: 20: 1300
		push!(kVals, k3)
	end
	return kVals
end

# ╔═╡ 671ed330-6169-4534-8d7a-dce9fb195aa6
function plotForAllK()
	xAxis = makeK()
	x = Float64.(xAxis)
	
	errors100 = Vector{Float32}([0.8469126, 0.82058996, 0.8186789, 0.7702022, 0.80273694, 0.73664343, 0.7782194, 0.7857748,0.73722, 0.7575105, 0.739798, 0.6857392, 0.77111703, 0.71797574, 0.6638033, 0.67553073, 0.74417984, 0.66009265, 0.70999414, 0.6417353, 0.6925206, 0.68221474, 0.69340724, 0.6402663, 0.71482444, 0.6589478, 0.6665416, 0.65098035, 0.6408982, 0.69009846, 0.6761508, 0.6355755, 0.6984321, 0.6183662, 0.65043896, 0.63089156, 0.66552186, 0.61856306, 0.64409167, 0.67613, 0.63868165, 0.66882896, 0.63169485, 0.62680566, 0.6336824, 0.65450317, 0.60416543, 0.6189229, 0.6331388, 0.60832036, 0.62177867, 0.6165226, 0.64692605, 0.6153062, 0.6441716, 0.64162153, 0.6301465, 0.6179201, 0.6224792, 0.63407916, 0.6398062, 0.6082923, 0.63036466, 0.62720394, 0.6432932, 0.65399086, 0.6181, 0.6425195, 0.6546198, 0.638612, 0.6379378, 0.61196023, 0.6478729, 0.6370727, 0.61658067, 0.6444863, 0.6318418, 0.62458575, 0.6258658, 0.62755376, 0.64241767, 0.6167826, 0.63424295, 0.64402217, 0.6440152, 0.62988245, 0.6114561])

	errors30 = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026,0.6251998, 0.6129371, 0.6356393, 0.64965755, 0.6143617, 0.63692033, 0.63235533, 0.62055176, 0.62385863, 0.6159714, 0.60391843, 0.5957163, 0.61433184, 0.5962978, 0.60283214, 0.609216, 0.58893234, 0.6196643, 0.6013699, 0.6132421, 0.5998086, 0.58648765, 0.58838505, 0.60396785, 0.61347085, 0.58777237, 0.59911895, 0.5991466, 0.59523267, 0.6160953, 0.5929585, 0.58883387, 0.6166172, 0.5729213, 0.5863747, 0.56732196, 0.57330203, 0.5804523, 0.56709754, 0.58270615, 0.60422766, 0.5949954, 0.60215366, 0.59080046, 0.60245615, 0.6075702, 0.6173462, 0.58491665, 0.55311984, 0.6089244, 0.5932132])

	errorsADAM = Vector{Float32}([0.87264293, 0.8465773, 0.8236581, 0.8130493, 0.79959095, 0.79338366, 0.78638136, 0.7667521, 0.7761658, 0.75353473, 0.7299678, 0.70520025, 0.7091497, 0.6923308, 0.68116254, 0.6691368, 0.65400285, 0.66997564, 0.6621977, 0.66864485, 0.6466609, 0.66057205, 0.6381094, 0.6391006, 0.6337631, 0.6338849, 0.6183152, 0.6401205, 0.62079376, 0.6074001, 0.61240196, 0.6067883, 0.60411537, 0.60303813, 0.5901207, 0.60828894, 0.6054845,0.5748628, 0.5779271, 0.59784937, 0.59243447, 0.58152497, 0.5855706, 0.5928106, 0.58672976, 0.59111017, 0.5668495, 0.56870484, 0.5819563, 0.54673874, 0.5743924, 0.58162165, 0.5590808, 0.5765937, 0.57895213, 0.56694686, 0.57087624, 0.54997784, 0.55277824, 0.5677217, 0.5616998, 0.5611124, 0.5702758, 0.57033503, 0.568493, 0.5431687, 0.56847775, 0.54195493, 0.55224246, 0.5523945, 0.5486482, 0.5529737, 0.55668664, 0.56556916, 0.5594028, 0.5720711, 0.5457715, 0.5497749, 0.55041516, 0.53702396, 0.5482921, 0.54438025, 0.547063, 0.5349238, 0.5609106, 0.5408945, 0.5287934])


	fig = Figure()
	Axis(fig[1, 1], xlabel = "Values of K", ylabel = "Test Error",
    title = "Test Error for changing K < 1300")
	lines(x, Float64.(errors30), color = :green, linewidth = 4, label = "Test Error 30 iterations")
	lines!(x, Float64.(errors100), color = :mediumblue, linewidth = 4,  label = "Test Error 100 iterations")
	lines!(x, Float64.(errorsADAM), color = :red3, linewidth = 4,  label = "Test Error 50 iterations (ADAM optimizer)")
	axislegend()
	current_figure()
end

# ╔═╡ f3583149-06ee-4b23-bbe9-2d329f454433
plotForAllK()

# ╔═╡ e7393775-4332-4fa1-990c-50de650c410b
#create the spaced values for the X = K axis
function makeKsmall()
	kVals = []
	for k in 4:2:18
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end
	return kVals
end

# ╔═╡ 9f9f7c41-b30b-4f18-9b42-9dc1344655c5
function plotForSmallK()
	xAxis = makeKsmall()
	x = Float64.(xAxis)
	
	errors100 = Vector{Float32}([0.8469126, 0.82058996, 0.8186789, 0.7702022, 0.80273694, 0.73664343, 0.7782194, 0.7857748,0.73722, 0.7575105, 0.739798, 0.6857392, 0.77111703, 0.71797574, 0.6638033, 0.67553073, 0.74417984, 0.66009265, 0.70999414, 0.6417353, 0.6925206, 0.68221474, 0.69340724, 0.6402663, 0.71482444, 0.6589478, 0.6665416, 0.65098035, 0.6408982, 0.69009846, 0.6761508, 0.6355755, 0.6984321, 0.6183662, 0.65043896, 0.63089156, 0.66552186,])

	errors30 = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026,0.6251998,])


	errors30Flattened = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026, 0.6251998])

	errors50 = Vector{Float32}([0.8418394, 0.82398224, 0.8066549, 0.8024235, 0.7856707, 0.75037694, 0.76385415, 0.7469445 ,0.775059, 0.7337958, 0.72878903, 0.71705425, 0.7028066, 0.7235079, 0.67875916, 0.695289, 0.6786978, 0.6474789, 0.6622247, 0.646214, 0.67248064, 0.66320246, 0.6946776, 0.63568264, 0.64054525, 0.6444316, 0.6394242, 0.60654306, 0.63820726, 0.62234634, 0.62871456, 0.63243186, 0.628539, 0.6163268, 0.62222314, 0.6225203, 0.6369632])


	errorsADAM = Vector{Float32}([0.87264293, 0.8465773, 0.8236581, 0.8130493, 0.79959095, 0.79338366, 0.78638136, 0.7667521, 0.7761658, 0.75353473, 0.7299678, 0.70520025, 0.7091497, 0.6923308, 0.68116254, 0.6691368, 0.65400285, 0.66997564, 0.6621977, 0.66864485, 0.6466609, 0.66057205, 0.6381094, 0.6391006, 0.6337631, 0.6338849, 0.6183152, 0.6401205, 0.62079376, 0.6074001, 0.61240196, 0.6067883, 0.60411537, 0.60303813, 0.5901207, 0.60828894, 0.6054845])

	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "Values of K", ylabel = "Test Error",
    title = "Test Error for changing K < 300")

	
	lines!(x, Float64.(errors30), color = :green, linewidth = 4, label = "Test Error 30 iterations")
	
	lines!(x, Float64.(errors30Flattened), color = :limegreen, linewidth = 4, label = "Test Error 30 iterations (flattened)")

	lines!(x, Float64.(errors50), color = :orange, linewidth = 4, label = "Test Error 50 iterations")
	
	lines!(x, Float64.(errors100), color = :mediumblue,linewidth = 4,  label = "Test Error 100 iterations")
	
	lines!(x, Float64.(errorsADAM), color = :red3,linewidth = 4,  label = "Test Error 50 iterations (ADAM optimizer)")

	axislegend()
	current_figure()

end

# ╔═╡ 9ee54a16-becb-4d5a-bb21-b90fafa72aae
plotForSmallK()

# ╔═╡ f113c40e-95bb-45ee-b298-df5c7111de41
md"""
## Errors For Change in Lambda
"""

# ╔═╡ b5ea5695-7d51-4c35-81aa-1b8bc533f5a7
function plotLambdaShort()
	xAxis = [1,2,3,4,5,6]
	x = Float64.(xAxis)


	# K = 30
	error50 = [0.7505983, 0.7575279, 0.7585855, 0.79362357, 0.8749909, 0.99293524]
	
	error50train = [0.6332979, 0.6278, 0.659313123, 0.728741 , 0.85968, .992850]

	nonZero50 = [0.728, 0.658, 0.45933333, 0.222, 0.09, 0.014]

	error300 = [0.9477384, 1.082734, 0.8318603, 0.9380298, 0.8100503, 0.9999991]

	error300train = [0.467723, 0.466609514, 0.47973, 0.5589 , 0.7412438, 0.99293524]

	nonZero300 = [0.762, 0.71666664, 0.538, 0.316, 0.086, 0.009333333]


	
	k300by50error = [0.6594371, 0.6770034, 0.74495465, 0.7837658, 0.90451115, 0.9239385]
	
	k300by50nonZero = [0.63626665, 0.45646667, 0.21086666, 0.11093333, 0.048333332, 0.0176]

	k300by300error = [0.83659023, 0.90575415, 0.8028276, 0.67472506, 0.77325, 0.9214313]
	
	k300by300train = [0.14435665148484086,0.143856570492788, 0.17695909308811505,0.3499011575849773,0.6119998547753202, 0.9164488100443546]

	k300by300nonZero = [0.6806, 0.5578, 0.3392, 0.09493333, 0.022466667, 0.006733333]

	


	K = 300
	
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "lambda = 10^x", ylabel = "Test Error vs Non Zero %",
    title = "Test Error and % Non zero for changing lambda")

	
	lines!(x, Float64.(error50), color = :darkgreen, linewidth = 4, label = "Test Error 50 iterations")

	#lines!(x, Float64.(error50train), color = :green, linewidth = 4, label = "Train Error 50 iterations")
	
	lines!(x, Float64.(nonZero50), color = :limegreen, linewidth = 4, label = "Non Zero % for 50 iterations")

	lines!(x, Float64.(error300), color = :darkblue, linewidth = 4, label = "Test Error 300 iterations")

	#lines!(x, Float64.(error300train), color = :blue2, linewidth = 4, label = "Train Error 300 iterations")
	
	lines!(x, Float64.(nonZero300), color = :skyblue, linewidth = 4, label = "Non Zero % for 300 iterations")


	lines!(x, Float64.(k300by300error), color = :darkred, linewidth = 4, label = "Test Error 300 iterations k = 300")

	#lines!(x, Float64.(k300by300train), color = :red2, linewidth = 4, label = "Train Error 300 iterations k = 300")
	
	lines!(x, Float64.(k300by300nonZero), color = :pink, linewidth = 4, label = "Non Zero % for 300 iterationsk k = 300")


	
	lines!(x, Float64.(k300by50error), color = :darkorange, linewidth = 4, label = "Test Error 50 iterations k = 300")

	lines!(x, Float64.(k300by50nonZero), color = :orange, linewidth = 4, label = "Non Zero % for 50 iterationsk k = 300")


	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()

end

# ╔═╡ 1658af13-d6ff-45f0-abf7-30cf8481c85a
plotLambdaShort()

# ╔═╡ c34730f1-2764-4baf-a027-1041a6e6b77a
md"""
## Proposed Lambda and K
"""

# ╔═╡ b8f4f03c-5a74-4b75-8a2f-cf7f7d019326
md"""
We want to minimize both errors and sparsity as we view the graphs above. Also, from a biological standpoint, we do not want to venture into such a large K such that any benefits of looking at behavior will be negated by complexity. With this in mind, we find 300 iterations for k = 30 and lambda = 10^5 to be interesting because the scarcity is very low while maintaining a reasonable test error.

"""

# ╔═╡ d6854005-d5e8-48be-952d-d9f3643ab89e
md"""
## Factors For Chosen K
"""

# ╔═╡ cbf10939-33a4-4190-a2a6-3119e99bde89


# ╔═╡ e46fa341-bec4-4a61-9442-4c8490bd5c79
md"""
# Run Prediction To Further Validate K and Lambda

We factor behavioral data in order to chose the optimal K and Lambda for generalization.
"""

# ╔═╡ f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
md"""
### Score Datasets
"""

# ╔═╡ e2969ff4-d52f-41f1-b58d-7f44c1691ed0
function get_best_score(scores)
	avg_scores = StatsBase.mean(scores, dims=2)[:]
	best_model = argmax(avg_scores)
	return best_model, avg_scores[best_model]
end

# ╔═╡ 88bb0010-1d00-41e7-9e68-9c3f51ec5c75
md"""
## Confusion Matrices
"""

# ╔═╡ f91b8212-bc00-4413-9a7d-407b95a0780a
VALIDATION_FOLDS = 101:103

# ╔═╡ 69dd42c8-9aea-4335-8c26-4b6a9b6f64f5
get_best_model(r) = tools.get_models()[get_best_score(r[3])[1]]

# ╔═╡ b2d70afa-105f-48c9-9b98-efd2cac9c627
# let
# 	fig = Figure(resolution=(500, 400))
# 	ax = Axis(fig[1, 1])
	
# 	hm = heatmap!(ax, 
# 		feature_importance[:moseq].w', 
# 		colormap=:magma)
	
# 	Colorbar(fig[1, 2], hm)
# 	fig
# end

# ╔═╡ 716fce5b-bb4a-4acb-b171-16800d890740
md"""
## Create Data
"""

# ╔═╡ 92fea346-b687-47ed-807c-0c553eddff6c
drug_names = ["2A", "2AC", "2C", "(2A)", "(2C)", "1A", "1B", "(1A)", "(1B)", ""]

# ╔═╡ fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
md"""
## Load Raw Behavioral Data
"""

# ╔═╡ 75cbd2d9-66a3-4878-b635-d5b48034a159
ids = get_all_ids()

# ╔═╡ b030272a-abe5-4bfd-bf19-c1ae5c8dc276
NUM_POS = 10

# ╔═╡ 454a5cec-f2e3-450d-96af-625ed4215887
NUM_VEL = 10

# ╔═╡ de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
NUM_EPOCH = 12

# ╔═╡ bd706862-a663-49d5-978b-425212943e56
mice = make_mice(
	ids; 
	num_position_bins=NUM_POS, 
	num_velocity_bins=NUM_VEL, 
	use_fos=false
)

# ╔═╡ ae3f1e96-9493-416f-90ff-16ee653e485d
num_mice = length(mice)

# ╔═╡ c2d787ab-d66a-4f1f-a639-7901b7238954
y = [m.drug for m in mice]

# ╔═╡ d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
test_folds = append!([tools.StratifiedKFold(y; n_folds=5, shuffle=true, random_state=i) for i in VALIDATION_FOLDS]...)

# ╔═╡ 5edd6e53-b983-45d6-8c91-62cdad350b85
num_classes = length(unique(y))

# ╔═╡ f09e6416-2916-4ddd-8d6a-ddccadbb375a
datadir(f) = joinpath("../../data/", f)

# ╔═╡ 081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
make_data_matrix = op -> mapreduce(m -> reshape(op(m), 1, :), vcat, mice)

# ╔═╡ 073e7c09-2541-4208-bf08-79dca6e24edb
md"""
## Factor Data
"""

# ╔═╡ ccc54e52-f188-4626-b47b-735439426072
function get_factors()
	list_factors = []
	for index in 1:29
		push!(list_factors, BSON.load("../../data/20-300/cfos_factor_results_behavior_run_$(index).bson")[:θ][1])
	end
	return list_factors
end


# ╔═╡ 66f59112-85f5-44c4-8309-b5215a48acdb
function create_dict_and_labels()
	feature_dict = Dict(:moseq => make_data_matrix(get_syllable_distribution),)
	labels = [:moseq,]
	factors = get_factors()
	behave_num = 1
	for factor in factors
		# create unique symbol, add to label and dict
		b_symbol = Symbol("behavior$(behave_num)")
		push!(labels, b_symbol)
		push!(feature_dict, b_symbol => factor)
		behave_num = behave_num + 1
	end
	return labels, feature_dict
end

# ╔═╡ 4d293e55-1af0-4304-8bf6-64f33b9fc9b4
labels, features = create_dict_and_labels()

# ╔═╡ a667f215-a073-4874-886d-ae04447ae749
begin
	results = Dict()
	for (k, X) in features
		results[k] = tools.train_classifier(X, y)
	end
end

# ╔═╡ 39722f9f-ccbe-46d6-85af-513463ebc9fa
begin
	confusion = Dict()
	for (k, X) in features
		θ = get_best_model(results[k])

		C = zeros(num_classes, num_classes)
		for (train, test) in test_folds
			tools.fit!(θ, X[train, :], y[train])
            
			ŷ = tools.sk.predict(θ, X[test, :])

			for (yi, ŷi) in zip(y[test], ŷ)
				C[yi, ŷi] += 1
			end
		end

		C = C ./ sum(C, dims=2)
		acc = diag(C)

		confusion[k] = (C=C, acc=acc)
	end

	"Confusion matrices computed"
end

# ╔═╡ 4b5a1953-e054-4859-aebd-6f111133ecb2
function make_confusion_plot()
	fig = Figure(resolution=(750, 500), fontsize=10)
	
	axes = [Axis(fig[i, j], xticklabelrotation=π/2) for j in 1:3, i in 1:2]

	hm = nothing
	for i in 1:6
		ax = axes[i]
		i = i + 10
		k = labels[i]
		(C, a) = confusion[k]
		
		hm = heatmap!(ax, C, 
			colorrange=(0, 1.0), colormap=:magma
		)
		ax.xticks = 1:10
		ax.xtickformat = xs -> drug_names
		ax.yticks = 1:10
		ax.ytickformat = ys -> drug_names
		
		ax.title = "$k : $(round(StatsBase.mean(a), digits=2))"
	end

	rowsize!(fig.layout, 1, Aspect(1, 1.0))
	rowsize!(fig.layout, 2, Aspect(1, 1.0))

	Colorbar(fig[1:2, 4], hm)
	
	return fig
end

# ╔═╡ fb40f084-63de-4847-b7a8-184f600d319f
make_confusion_plot()

# ╔═╡ 47233608-1d40-44fb-b35a-f5786bd8010c
function plot_acc_for_k()
	accuracy = []
	# loop through the accuracies
	for i in 1:29
		
		k = labels[i]
		(C,a) = confusion[k]
		push!(accuracy, round(StatsBase.mean(a), digits=2))
	end
	
	# create the k values
	xAxis = []
	for k2 in 20: 10: 300
		push!(xAxis, k2)
	end
	x = Float64.(xAxis)

	# create the figure and plot the line
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "K", ylabel = "Accuracy",
    title = "Change in Accuracy over changing k")

	lines!(x, Float64.(accuracy), color = :darkgreen, linewidth = 4, label = "Accuracy at iterations = 50")
	scatter!(x, Float64.(accuracy))
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()
		
end

# ╔═╡ 35c4d141-e5ca-44f0-8700-ddc0a4f31a71
 plot_acc_for_k()

# ╔═╡ 70cdfc96-e5ba-482c-9aff-631f1b89c793
num_datasets = length(features)

# ╔═╡ 83683443-eeae-48c6-a822-4ea2a8ce5e24
# behavior_factors = BSON.load("../../data/BSON30-200/cfos_factor_results_behavior_48.bson")[:θ][1];

# ╔═╡ 08bb1a53-36c4-44dc-bf0c-cd85d184bef6
factors_list = get_factors()

# ╔═╡ Cell order:
# ╠═70db7f44-8bba-4cc6-9d03-60b85319f1bd
# ╠═e5f85fff-47f6-405b-9d4a-edd3200c2d5a
# ╠═488787ff-4f7f-42b5-8462-11e36a473ce6
# ╠═9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
# ╠═38cc281c-124a-44b6-b2da-007f050e60c2
# ╠═385f5b84-cd21-435b-af9c-33676d4b5f70
# ╠═7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
# ╠═13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
# ╠═1d5f6399-15a4-42ef-9207-1f8cab07290b
# ╠═713c4727-64bb-4ee4-b94c-6d718aec6f46
# ╟─3cc2994e-f759-4d12-a6be-2f7916a1b9ee
# ╟─a8a59aa4-a0a4-4745-93ec-9036ed1ab7c5
# ╟─4452efc3-c911-481a-b2cc-1a48a2c3f668
# ╟─671ed330-6169-4534-8d7a-dce9fb195aa6
# ╠═f3583149-06ee-4b23-bbe9-2d329f454433
# ╟─e7393775-4332-4fa1-990c-50de650c410b
# ╟─9f9f7c41-b30b-4f18-9b42-9dc1344655c5
# ╠═9ee54a16-becb-4d5a-bb21-b90fafa72aae
# ╟─f113c40e-95bb-45ee-b298-df5c7111de41
# ╟─b5ea5695-7d51-4c35-81aa-1b8bc533f5a7
# ╠═1658af13-d6ff-45f0-abf7-30cf8481c85a
# ╠═c34730f1-2764-4baf-a027-1041a6e6b77a
# ╟─b8f4f03c-5a74-4b75-8a2f-cf7f7d019326
# ╟─d6854005-d5e8-48be-952d-d9f3643ab89e
# ╠═cbf10939-33a4-4190-a2a6-3119e99bde89
# ╟─e46fa341-bec4-4a61-9442-4c8490bd5c79
# ╟─f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
# ╟─a667f215-a073-4874-886d-ae04447ae749
# ╟─e2969ff4-d52f-41f1-b58d-7f44c1691ed0
# ╠═88bb0010-1d00-41e7-9e68-9c3f51ec5c75
# ╠═f91b8212-bc00-4413-9a7d-407b95a0780a
# ╠═d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
# ╠═69dd42c8-9aea-4335-8c26-4b6a9b6f64f5
# ╠═39722f9f-ccbe-46d6-85af-513463ebc9fa
# ╟─fb40f084-63de-4847-b7a8-184f600d319f
# ╠═4b5a1953-e054-4859-aebd-6f111133ecb2
# ╠═47233608-1d40-44fb-b35a-f5786bd8010c
# ╠═35c4d141-e5ca-44f0-8700-ddc0a4f31a71
# ╟─b2d70afa-105f-48c9-9b98-efd2cac9c627
# ╟─716fce5b-bb4a-4acb-b171-16800d890740
# ╠═66f59112-85f5-44c4-8309-b5215a48acdb
# ╠═4d293e55-1af0-4304-8bf6-64f33b9fc9b4
# ╠═5edd6e53-b983-45d6-8c91-62cdad350b85
# ╠═92fea346-b687-47ed-807c-0c553eddff6c
# ╠═70cdfc96-e5ba-482c-9aff-631f1b89c793
# ╟─fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
# ╠═75cbd2d9-66a3-4878-b635-d5b48034a159
# ╠═b030272a-abe5-4bfd-bf19-c1ae5c8dc276
# ╠═454a5cec-f2e3-450d-96af-625ed4215887
# ╠═de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
# ╠═bd706862-a663-49d5-978b-425212943e56
# ╠═ae3f1e96-9493-416f-90ff-16ee653e485d
# ╠═c2d787ab-d66a-4f1f-a639-7901b7238954
# ╠═f09e6416-2916-4ddd-8d6a-ddccadbb375a
# ╠═081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
# ╟─073e7c09-2541-4208-bf08-79dca6e24edb
# ╠═ccc54e52-f188-4626-b47b-735439426072
# ╠═83683443-eeae-48c6-a822-4ea2a8ce5e24
# ╠═08bb1a53-36c4-44dc-bf0c-cd85d184bef6
