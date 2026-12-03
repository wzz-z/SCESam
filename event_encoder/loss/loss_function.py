import torch
import torch.nn as nn



def structure_l2_loss(input1, input2):
    return torch.mean((input1 - input2) ** 2)


def tokens_from_feature(feature):
    return feature.flatten(2).transpose(1, 2)


def token_l2_loss(input1, input2):
    return torch.sum((input1 - input2) ** 2, dim=-1).mean()


def compute_sparse_alignment_loss(image_embeddings_dict, evimg_embeddings_dict, block_feature_indexes, block_loss_weight, sparse_matrix_dict):

    total_similarity_loss = 0.
    source_similarity_loss_list = []
    similarity_loss_list = []
    for i in range(len(block_feature_indexes)):
        block_index = block_feature_indexes[i]
        block_weight = block_loss_weight[i]
        sparse_matrix = sparse_matrix_dict["block_{}".format(block_index)]
        image_tokens = tokens_from_feature(image_embeddings_dict["block_{}".format(block_index)])
        evimg_tokens = tokens_from_feature(evimg_embeddings_dict["block_{}".format(block_index)])
        sparse_image_tokens = torch.bmm(sparse_matrix, image_tokens)

        source_block_loss = token_l2_loss(image_tokens, evimg_tokens)
        block_loss = token_l2_loss(sparse_image_tokens, evimg_tokens)

        total_similarity_loss += block_weight * block_loss

        source_similarity_loss_list.append(source_block_loss)
        similarity_loss_list.append(block_loss)

    return total_similarity_loss,source_similarity_loss_list,similarity_loss_list




class TotalLoss(torch.nn.Module):
    def __init__(self, block_feature_indexes,block_loss_weight, struct_loss_weight=0.5):
        super(TotalLoss, self).__init__()
        self.block_feature_indexes = block_feature_indexes
        self.block_loss_weight = block_loss_weight
        self.struct_loss_weight = struct_loss_weight

    def forward(self, image_embeddings_dict, evimg_embeddings_dict, sparse_matrix_dict,img_high_freq,env_high_freq):
        struct_loss = structure_l2_loss(img_high_freq,env_high_freq).to(img_high_freq.device)
        similarity_loss,source_similarity_loss_list,similarity_loss_list = compute_sparse_alignment_loss(image_embeddings_dict, evimg_embeddings_dict, self.block_feature_indexes, self.block_loss_weight, sparse_matrix_dict)
        
        # print(struct_loss)
        # print(similarity_loss)
        return similarity_loss + self.struct_loss_weight * struct_loss,source_similarity_loss_list,similarity_loss_list
