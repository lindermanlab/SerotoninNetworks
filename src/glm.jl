using GLM
using SerotoninNetworks

struct Model
    X
    y
    family::String
    link::String
end

"""
Matrix of size num_mice x num_drug_conditions
"""
function make_data_matrix(mice)

end

"""
Matrix of size num_mice x num_brain_regions
"""
function make_response_matrix(mice)

end 

function model(mice;family::String=nothing,link::String=nothing,θ=1)
    X = make_data_matrix(mice)
    y = make_response_matrix(mice)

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

    return Model(X,y,f,l)
end

function fit_glm(glm::Model)
    fit = glm(glm.X, glm.y, glm.family, glm.link)
end