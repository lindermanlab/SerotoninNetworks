using GLM
using SerotoninNetworks
using DataFrames
using Plots 

mutable struct Model
    X
    y
    family
    link
    drug_labels
    region_labels
    coefs
end

"""
Matrix of size num_mice x num_drug_conditions
"""
function make_data_matrix(mice)
    drugs = get_drug.(mice)
    drug_labels = sort(unique(drugs))
    M = zeros(length(mice),length(drug_labels))
    for (i,d) in enumerate(drugs)
        # get the label
        idx = findall(x->x==d,drug_labels)[1]
        M[i,idx]=1
    end
    # Add ones for saline condition 
    saline_idx = findall(x->x==10,drug_labels)[1]
    if isnothing(saline_idx)
        # add another column
        M = hcat(M,ones(length(mice)))
    else
        # add to saline idx column
        M[:,saline_idx] .= ones(length(mice))
    end
    return drug_labels, M
end

"""
Matrix of size num_mice x num_brain_regions
"""
function make_response_matrix(mice)
    cfos = get_cfos_regions.(mice)
    for i in 1:length(mice)
        cfos[i]["id"]=i
    end
    df = vcat(cfos...)
    gdf = groupby(df, :r)

    # Make the response Matrix
    M = zeros(length(mice),length(gdf))
    region_labels = []
    for (j,g) in enumerate(gdf)
        push!(region_labels,g.r[1]) # Here, we should get the actual brain area name
        for r in eachrow(g)
            M[r.id,j] = r.i_sum
        end
    end
    idx = sortperm(region_labels)
    return region_labels[idx], M[:,idx]
end 

function model(mice;family=nothing,θ=1)
    drug_labels, X = make_data_matrix(mice)
    region_labels, y = make_response_matrix(mice)

    if family=="Bernoulli"
        f = Bernoulli()
        l = LogitLink()
    elseif family=="Binomial"
        f = Binomial()
        l = LogitLink()
    elseif family=="Gamma"
        f = Gamma()
        l = InverseLink()
    elseif family=="Normal"
        f = Normal()
        l = IdentityLink()
    elseif family=="LogNormal"
        # Add 1 to each of the points and take the log 
        y = log.(y .+ 1)
        f = Normal()
        l = IdentityLink()
    elseif family=="Poisson"
        f = Poisson()
        l = LogLink()
    elseif family=="NegativeBinomial"
        f = NegativeBinomial(θ) 
        l = LogLink()
    elseif isnothing(family)
        f = NegativeBinomial(θ)
        l = LogLink()
    end

    return Model(X,y,f,l,drug_labels,region_labels,nothing)
end

function fit_glm!(m::Model)
    X = m.X
    y = m.y

    coef_mat = zeros(size(X)[2], size(y)[2])
    for (idx,yr) in enumerate(eachcol(y))
        print(idx,"-")
        result = glm(X, yr, m.family, m.link)
        coef_mat[:,idx] = coef(result)
    end
    m.coefs = coef_mat
end

function plot_data(m::Model)
    heatmap(m.coefs, xticks=[], yticks=m.drug_labels)
    title!("GLM coefficients")
    xlabel!("Brain region")
    ylabel!("Drug condition")
end